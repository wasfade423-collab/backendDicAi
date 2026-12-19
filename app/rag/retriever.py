"""Recherche des extraits utiles dans ChromaDB (documents PDF et opportunités)."""
from __future__ import annotations

import logging

from ..config import settings
from .embeddings import encoder_async

log = logging.getLogger("dic.retriever")

TOP_K = 4


class RechercheIndisponible(Exception):
    """ChromaDB est injoignable : le serveur continue, l'API répond proprement."""


def _collection_documents():
    import chromadb

    client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_or_create_collection(
        settings.chroma_collection_documents, metadata={"hnsw:space": "cosine"}
    )


def _collection_opportunites():
    import chromadb

    client = chromadb.PersistentClient(path=settings.chroma_path)
    return client.get_or_create_collection(
        settings.chroma_collection_opportunities, metadata={"hnsw:space": "cosine"}
    )


_documents = None
_opportunites = None


def definir_collections(documents=None, opportunites=None) -> None:
    """Injecte des collections (tests) ou remet les valeurs par défaut (None)."""
    global _documents, _opportunites
    _documents = documents
    _opportunites = opportunites


def _obtenir_documents():
    global _documents
    if _documents is None:
        _documents = _collection_documents()
    return _documents


def _obtenir_opportunites():
    global _opportunites
    if _opportunites is None:
        _opportunites = _collection_opportunites()
    return _opportunites


def _n_resultats(collection, top_k: int = TOP_K) -> int:
    try:
        total = collection.count()
    except Exception as exc:
        raise RechercheIndisponible(f"ChromaDB indisponible : {exc}") from exc
    return max(0, min(top_k, total))


def _interroger(collection, vecteur: list[float], where: dict | None = None) -> dict:
    n = _n_resultats(collection)
    if n == 0:
        return {"documents": [[]], "metadatas": [[]]}
    try:
        kwargs = {
            "query_embeddings": [vecteur],
            "n_results": n,
            "include": ["documents", "metadatas"],
        }
        if where:
            kwargs["where"] = where
        return collection.query(**kwargs)
    except Exception as exc:
        raise RechercheIndisponible(f"ChromaDB indisponible : {exc}") from exc


def _extrait_document(texte: str, meta: dict) -> dict:
    page = meta.get("page_number")
    return {
        "titre": meta.get("nom") or "Document",
        "url": "",
        "page": int(page) if page not in (None, "") else None,
        "type": "document",
        "date_limite": None,
        "texte": texte or "",
    }


def _extrait_opportunite(texte: str, meta: dict) -> dict:
    titre = meta.get("title") or (texte.split("\n", 1)[0] if texte else "Opportunité")
    return {
        "titre": titre,
        "url": meta.get("url") or "",
        "page": None,
        "type": "opportunité",
        "date_limite": meta.get("deadline") or None,
        "texte": texte or "",
    }


def _lire_resultats(brut: dict, convertir) -> list[dict]:
    documents = (brut.get("documents") or [[]])[0] or []
    metadatas = (brut.get("metadatas") or [[]])[0] or []
    extraits = []
    for texte, meta in zip(documents, metadatas):
        extraits.append(convertir(texte or "", meta or {}))
    return extraits


async def rechercher(question: str) -> list[dict]:
    """Retourne jusqu'à 4 extraits PDF + 4 opportunités ouvertes."""
    try:
        vecteurs = await encoder_async([question])
        vecteur = vecteurs[0]
        docs = _lire_resultats(_interroger(_obtenir_documents(), vecteur), _extrait_document)
        opps = _lire_resultats(
            _interroger(_obtenir_opportunites(), vecteur, where={"status": "open"}),
            _extrait_opportunite,
        )
    except RechercheIndisponible:
        raise
    except Exception as exc:
        log.error("Recherche impossible : %s", exc)
        raise RechercheIndisponible("La recherche documentaire est temporairement indisponible.") from exc

    log.info("Recherche : %d extrait(s) document, %d opportunité(s)", len(docs), len(opps))
    return docs + opps
