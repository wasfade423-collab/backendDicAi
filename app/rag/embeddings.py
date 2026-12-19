"""Embeddings Sentence Transformers, chargés seulement au premier appel."""
from __future__ import annotations

import asyncio
import logging
from typing import Protocol

from ..config import settings

log = logging.getLogger("dic.embeddings")


class Encodeur(Protocol):
    """Tout objet capable de transformer des textes en vecteurs."""

    def encoder(self, textes: list[str]) -> list[list[float]]:
        ...


class EncodeurSentenceTransformer:
    """Encodeur réel, basé sur le modèle défini dans la configuration."""

    def __init__(self, modele) -> None:
        self._modele = modele

    def encoder(self, textes: list[str]) -> list[list[float]]:
        if not textes:
            return []
        vecteurs = self._modele.encode(textes, normalize_embeddings=True)
        return [vecteur.tolist() for vecteur in vecteurs]


_encodeur: Encodeur | None = None


def definir_encodeur(encodeur: Encodeur | None) -> None:
    """Injecte un encodeur (utile dans les tests, pour éviter le réseau)."""
    global _encodeur
    _encodeur = encodeur


def get_encodeur() -> Encodeur:
    """Charge le modèle une seule fois (lazy loading)."""
    global _encodeur
    if _encodeur is None:
        from sentence_transformers import SentenceTransformer

        log.info("Chargement du modèle d'embeddings %s", settings.embedding_model)
        modele = SentenceTransformer(settings.embedding_model)
        _encodeur = EncodeurSentenceTransformer(modele)
        log.info("Modèle d'embeddings prêt")
    return _encodeur


def encoder(textes: list[str]) -> list[list[float]]:
    """Encode une liste de textes (appel bloquant, à lancer hors de la boucle FastAPI)."""
    return get_encodeur().encoder(textes)


async def encoder_async(textes: list[str]) -> list[list[float]]:
    """Version non bloquante : le calcul part dans un thread."""
    return await asyncio.to_thread(encoder, textes)
