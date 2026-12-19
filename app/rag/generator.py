"""Appel de Gemini pour rédiger la réponse, sans bloquer FastAPI."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

import httpx

from ..config import settings

log = logging.getLogger("dic.generator")

# Client injectable : une fonction (prompt) -> texte, pour les tests sans réseau.
_client: Callable[[str], str] | None = None


class GenerationIndisponible(Exception):
    """Gemini est absent ou en panne : l'API doit répondre 503, sans planter."""


def definir_client(client: Callable[[str], str] | None) -> None:
    """Injecte un faux Gemini (tests) ou rétablit l'appel réel (None)."""
    global _client
    _client = client


def _appeler_gemini(prompt: str) -> str:
    if not settings.gemini_api_key:
        raise GenerationIndisponible("GEMINI_API_KEY manquante (voir .env.example)")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.gemini_model}:generateContent"
    body = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2},
    }
    headers = {"x-goog-api-key": settings.gemini_api_key, "Content-Type": "application/json"}
    try:
        resp = httpx.post(url, json=body, headers=headers, timeout=60)
        resp.raise_for_status()
        parts = resp.json()["candidates"][0]["content"]["parts"]
    except httpx.TimeoutException as exc:
        raise GenerationIndisponible("Délai dépassé en appelant Gemini") from exc
    except httpx.HTTPError as exc:
        raise GenerationIndisponible("Erreur de l'API Gemini") from exc
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise GenerationIndisponible("Réponse Gemini inattendue") from exc
    texte = "".join(p.get("text", "") for p in parts).strip()
    if not texte:
        raise GenerationIndisponible("Réponse Gemini vide")
    return texte


def generer(prompt: str) -> str:
    """Génère une réponse (appel bloquant, à lancer hors de la boucle FastAPI)."""
    try:
        if _client is not None:
            texte = _client(prompt)
        else:
            texte = _appeler_gemini(prompt)
    except GenerationIndisponible:
        raise
    except Exception as exc:
        log.error("Génération impossible : %s", exc)
        raise GenerationIndisponible("Le modèle de réponse est temporairement indisponible.") from exc
    if not isinstance(texte, str) or not texte.strip():
        raise GenerationIndisponible("Réponse Gemini vide")
    return texte.strip()


async def generer_async(prompt: str) -> str:
    """Version non bloquante : l'appel Gemini part dans un thread."""
    return await asyncio.to_thread(generer, prompt)
