"""Base vectorielle ChromaDB (optionnelle). MySQL reste la référence ; Chroma sert au RAG.

Activer avec ENABLE_VECTORSTORE=true et pip install chromadb sentence-transformers."""
from __future__ import annotations

import logging

from .config import settings

log = logging.getLogger("dic.vectorstore")
_store = None
_failed = False


class VectorStore:
    def __init__(self) -> None:
        import chromadb
        from chromadb.utils import embedding_functions

        client = chromadb.PersistentClient(path=settings.chroma_path)
        embedder = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=settings.embedding_model)
        self.collection = client.get_or_create_collection(
            "dic_opportunities", embedding_function=embedder, metadata={"hnsw:space": "cosine"}
        )

    @staticmethod
    def _document(o: dict) -> str:
        parts = [o["title"], f"Catégorie : {o['category']}", f"Source : {o['source']}"]
        if o.get("description"):
            parts.append(o["description"])
        if o.get("location"):
            parts.append(f"Lieu : {o['location']}")
        if o.get("deadline"):
            parts.append(f"Date limite : {o['deadline']}")
        if o.get("start_date"):
            parts.append(f"Début : {o['start_date']}")
        if o.get("url"):
            parts.append(f"Lien officiel : {o['url']}")
        return "\n".join(parts)

    def upsert(self, opportunities: list[dict]) -> None:
        if not opportunities:
            return
        self.collection.upsert(
            ids=[str(o["id"]) for o in opportunities],
            documents=[self._document(o) for o in opportunities],
            metadatas=[
                {
                    "title": o["title"],
                    "source": o["source"],
                    "category": o["category"],
                    "deadline": o.get("deadline") or "",
                    "url": o.get("url") or "",
                    "status": o["status"],
                }
                for o in opportunities
            ],
        )

    def delete(self, ids: list[int]) -> None:
        if ids:
            self.collection.delete(ids=[str(i) for i in ids])


def get_vectorstore() -> VectorStore | None:
    """Retourne le magasin vectoriel, ou None s'il est désactivé ou indisponible."""
    global _store, _failed
    if not settings.vectorstore_enabled or _failed:
        return None
    if _store is None:
        try:
            _store = VectorStore()
        except Exception as exc:  # chromadb absent, modèle introuvable...
            log.error("ChromaDB indisponible (%s) : la veille continue sans base vectorielle", exc)
            _failed = True
            return None
    return _store


def identifiant_chunk(document_id: int, chunk_index: int) -> str:
    return f"doc-{document_id}-chunk-{chunk_index}"


class DocumentVectorStore:
    """Collection ChromaDB `dic_documents` : morceaux de PDF pour le RAG.

    Les embeddings sont calculés par `app.rag.embeddings`, ce qui permet
    d'injecter un encodeur factice dans les tests.
    """

    def __init__(
        self,
        chemin: str | None = None,
        nom_collection: str | None = None,
        encodeur=None,
        client=None,
    ) -> None:
        import chromadb

        self._encodeur = encodeur
        self._nom = nom_collection or settings.chroma_collection_documents
        self._client = client or chromadb.PersistentClient(path=chemin or settings.chroma_path)
        self.collection = self._ouvrir_collection()

    def _ouvrir_collection(self):
        return self._client.get_or_create_collection(
            self._nom, metadata={"hnsw:space": "cosine"}
        )

    def _vecteurs(self, textes: list[str]) -> list[list[float]]:
        if self._encodeur is not None:
            return self._encodeur.encoder(textes)
        from .rag.embeddings import encoder

        return encoder(textes)

    def indexer(self, morceaux: list[dict]) -> None:
        """Ajoute ou met à jour des morceaux. Chaque dict porte content + métadonnées."""
        if not morceaux:
            return
        textes = [m["content"] for m in morceaux]
        self.collection.upsert(
            ids=[identifiant_chunk(m["document_id"], m["chunk_index"]) for m in morceaux],
            documents=textes,
            embeddings=self._vecteurs(textes),
            metadatas=[
                {
                    "nom": m["nom"],
                    "page_number": int(m["page_number"]),
                    "ajoute_le": m["ajoute_le"],
                    "document_id": int(m["document_id"]),
                    "chunk_index": int(m["chunk_index"]),
                }
                for m in morceaux
            ],
        )
        log.info("%d morceau(x) indexé(s) dans %s", len(morceaux), self._nom)

    def supprimer_document(self, document_id: int) -> None:
        """Retire de ChromaDB tous les morceaux d'un document."""
        self.collection.delete(where={"document_id": int(document_id)})
        log.info("Morceaux du document %s retirés de %s", document_id, self._nom)

    def vider(self) -> None:
        """Efface la collection pour la reconstruire depuis MySQL."""
        self._client.delete_collection(self._nom)
        self.collection = self._ouvrir_collection()
        log.info("Collection %s vidée, prête à être reconstruite", self._nom)

    def compter(self) -> int:
        return self.collection.count()


_documents_store: DocumentVectorStore | None = None


def get_document_store() -> DocumentVectorStore:
    """Magasin vectoriel des PDF (créé à la première utilisation)."""
    global _documents_store
    if _documents_store is None:
        _documents_store = DocumentVectorStore()
    return _documents_store


def definir_document_store(store: DocumentVectorStore | None) -> None:
    """Injecte un magasin de documents (tests) ou rétablit le magasin réel."""
    global _documents_store
    _documents_store = store


class OpportunityVectorStore:
    """Collection ChromaDB `dic_opportunities` indexée avec notre encodeur RAG."""

    def __init__(
        self,
        chemin: str | None = None,
        nom_collection: str | None = None,
        encodeur=None,
        client=None,
    ) -> None:
        import chromadb

        self._encodeur = encodeur
        self._nom = nom_collection or settings.chroma_collection_opportunities
        self._client = client or chromadb.PersistentClient(path=chemin or settings.chroma_path)
        self.collection = self._ouvrir_collection()

    def _ouvrir_collection(self):
        return self._client.get_or_create_collection(
            self._nom, metadata={"hnsw:space": "cosine"}
        )

    def _vecteurs(self, textes: list[str]) -> list[list[float]]:
        if self._encodeur is not None:
            return self._encodeur.encoder(textes)
        from .rag.embeddings import encoder

        return encoder(textes)

    @staticmethod
    def _texte(o: dict) -> str:
        return VectorStore._document(o)

    def indexer(self, opportunities: list[dict]) -> None:
        if not opportunities:
            return
        textes = [self._texte(o) for o in opportunities]
        self.collection.upsert(
            ids=[str(o["id"]) for o in opportunities],
            documents=textes,
            embeddings=self._vecteurs(textes),
            metadatas=[
                {
                    "title": o["title"],
                    "source": o["source"],
                    "category": o["category"],
                    "deadline": o.get("deadline") or "",
                    "url": o.get("url") or "",
                    "status": o["status"],
                }
                for o in opportunities
            ],
        )
        log.info("%d opportunité(s) indexée(s) dans %s", len(opportunities), self._nom)

    def vider(self) -> None:
        self._client.delete_collection(self._nom)
        self.collection = self._ouvrir_collection()
        log.info("Collection %s vidée, prête à être reconstruite", self._nom)

    def compter(self) -> int:
        return self.collection.count()


_opportunity_store: OpportunityVectorStore | None = None


def get_opportunity_store() -> OpportunityVectorStore:
    global _opportunity_store
    if _opportunity_store is None:
        _opportunity_store = OpportunityVectorStore()
    return _opportunity_store


def definir_opportunity_store(store: OpportunityVectorStore | None) -> None:
    global _opportunity_store
    _opportunity_store = store


def reindexer_opportunites(store=None) -> int:
    """Reconstruit `dic_opportunities` à partir des annonces ouvertes dans MySQL."""
    from sqlalchemy import select

    from .db import Opportunity, opp_to_dict, session_scope

    magasin = store if store is not None else get_opportunity_store()
    magasin.vider()
    with session_scope() as session:
        lignes = [
            opp_to_dict(o)
            for o in session.scalars(select(Opportunity).where(Opportunity.status == "open"))
        ]
    magasin.indexer(lignes)
    log.info("Réindexation des opportunités terminée : %d annonce(s)", len(lignes))
    return len(lignes)
