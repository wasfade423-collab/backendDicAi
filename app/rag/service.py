"""Service RAG : recherche, prompt, génération, sources et historique MySQL."""
from __future__ import annotations

import logging

from ..db import derniers_echanges, enregistrer_echange, session_scope
from .generator import generer_async
from .prompt import REPONSE_SANS_INFO, construire_prompt
from .retriever import rechercher

log = logging.getLogger("dic.rag")


def sources_uniques(extraits: list[dict]) -> list[dict]:
    """Déduplique les sources (même titre, même url, même type)."""
    vues: set[tuple[str, str, str]] = set()
    sources = []
    for extrait in extraits:
        source = {
            "titre": extrait.get("titre") or "",
            "url": extrait.get("url") or "",
            "type": extrait.get("type") or "document",
        }
        cle = (source["titre"], source["url"], source["type"])
        if cle in vues:
            continue
        vues.add(cle)
        sources.append(source)
    return sources


def _historique(session_id: str) -> list:
    with session_scope() as session:
        return derniers_echanges(session, session_id, limite=5)


def _enregistrer(session_id: str, question: str, reponse: str, sources: list[dict]) -> None:
    with session_scope() as session:
        enregistrer_echange(session, session_id, question, reponse, sources)


async def repondre(question: str, session_id: str) -> dict:
    """Répond à une question et enregistre l'échange dans `conversations`."""
    extraits = await rechercher(question)
    historique = _historique(session_id)

    if not extraits:
        reponse = REPONSE_SANS_INFO
        sources: list[dict] = []
        log.info("Aucun extrait pour la session %s", session_id)
    else:
        prompt = construire_prompt(question, extraits, historique)
        reponse = await generer_async(prompt)
        sources = sources_uniques(extraits)
        log.info("Réponse générée pour la session %s (%d source(s))", session_id, len(sources))

    _enregistrer(session_id, question, reponse, sources)
    return {"answer": reponse, "sources": sources}
