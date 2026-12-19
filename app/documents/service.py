"""Ingestion d'un PDF : validation, déduplication, MySQL, embeddings, ChromaDB."""
from __future__ import annotations

import logging

from ..db import (
    creer_document,
    lister_chunks_pour_index,
    session_scope,
    supprimer_document,
    trouver_document_par_hash,
)
from ..vectorstore import get_document_store
from .chunker import decouper_pages
from .pdf_loader import extraire_pdf, sha256_fichier, verifier_format_pdf, verifier_taille

log = logging.getLogger("dic.documents")


def _magasin(store):
    return store if store is not None else get_document_store()


def _reponse_doublon(document) -> dict:
    return {
        "status": "duplicate",
        "document_id": document.id,
        "nom": document.nom,
        "hash": document.hash,
        "nb_pages": document.nb_pages,
        "nb_chunks": 0,
        "message": "Ce PDF a déjà été indexé : il n'est pas retraité.",
    }


def ingerer_pdf(contenu: bytes, nom: str, store=None) -> dict:
    """Chaîne complète d'ingestion. Un hash déjà connu n'est jamais retraité."""
    verifier_taille(contenu)
    verifier_format_pdf(contenu)
    empreinte = sha256_fichier(contenu)

    with session_scope() as session:
        existant = trouver_document_par_hash(session, empreinte)
        if existant:
            log.info("Doublon ignoré pour %s (hash déjà connu)", nom)
            return _reponse_doublon(existant)

    extrait = extraire_pdf(contenu)
    morceaux = decouper_pages(extrait["pages"])
    nom_propre = (nom or "document.pdf").strip() or "document.pdf"

    with session_scope() as session:
        existant = trouver_document_par_hash(session, empreinte)
        if existant:
            log.info("Doublon ignoré pour %s (hash déjà connu)", nom)
            return _reponse_doublon(existant)
        document = creer_document(
            session,
            nom=nom_propre,
            hash_sha256=empreinte,
            nb_pages=extrait["nb_pages"],
            chunks=morceaux,
        )
        document_id = document.id
        ajoute_le = document.ajoute_le.isoformat()
        nb_pages = document.nb_pages

    a_indexer = [
        {
            "document_id": document_id,
            "nom": nom_propre,
            "ajoute_le": ajoute_le,
            "chunk_index": m["chunk_index"],
            "page_number": m["page_number"],
            "content": m["content"],
        }
        for m in morceaux
    ]
    try:
        _magasin(store).indexer(a_indexer)
    except Exception:
        log.exception("Indexation ChromaDB impossible pour %s : MySQL reste la référence", nom_propre)
        raise

    log.info("Document %s enregistré : %d page(s), %d morceau(x)", nom_propre, nb_pages, len(morceaux))
    return {
        "status": "created",
        "document_id": document_id,
        "nom": nom_propre,
        "hash": empreinte,
        "nb_pages": nb_pages,
        "nb_chunks": len(morceaux),
        "message": "PDF indexé.",
    }


def supprimer_document_complet(document_id: int, store=None) -> bool:
    """Supprime le document de MySQL (chunks en cascade) puis de ChromaDB."""
    with session_scope() as session:
        supprime = supprimer_document(session, document_id)
    if not supprime:
        log.info("Suppression ignorée : document %s introuvable", document_id)
        return False
    _magasin(store).supprimer_document(document_id)
    log.info("Document %s supprimé de MySQL et de ChromaDB", document_id)
    return True


def reindexer_documents(store=None) -> int:
    """Reconstruit `dic_documents` dans ChromaDB à partir de `document_chunks`."""
    magasin = _magasin(store)
    magasin.vider()
    with session_scope() as session:
        morceaux = lister_chunks_pour_index(session)
    magasin.indexer(morceaux)
    log.info("Réindexation terminée : %d morceau(x) restauré(s) depuis MySQL", len(morceaux))
    return len(morceaux)
