"""Synthèse vocale gratuite via edge-tts (voix française configurable)."""
from __future__ import annotations

import logging
from collections.abc import Callable

from ..config import settings

log = logging.getLogger("dic.tts")

# Synthétiseur injectable : (texte) -> octets MP3, sync ou async.
_synthetiseur: Callable | None = None


class SyntheseIndisponible(Exception):
    """edge-tts est indisponible : l'API doit répondre 503, sans planter."""


def definir_synthetiseur(synthetiseur: Callable | None) -> None:
    """Injecte un faux TTS (tests) ou rétablit edge-tts (None)."""
    global _synthetiseur
    _synthetiseur = synthetiseur


async def _appeler_edge_tts(texte: str) -> bytes:
    try:
        import edge_tts
    except ImportError as exc:
        raise SyntheseIndisponible("edge-tts n'est pas installé") from exc

    try:
        communicate = edge_tts.Communicate(texte, settings.tts_voice)
        morceaux: list[bytes] = []
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio":
                morceaux.append(chunk["data"])
    except SyntheseIndisponible:
        raise
    except Exception as exc:
        raise SyntheseIndisponible("La synthèse vocale est temporairement indisponible.") from exc

    audio = b"".join(morceaux)
    if not audio:
        raise SyntheseIndisponible("La synthèse vocale n'a produit aucun son")
    return audio


async def synthetiser(texte: str) -> bytes:
    """Retourne des octets MP3 (audio/mpeg) pour le texte donné."""
    if not (texte or "").strip():
        raise SyntheseIndisponible("Aucun texte à synthétiser")
    try:
        if _synthetiseur is not None:
            resultat = _synthetiseur(texte)
            if hasattr(resultat, "__await__"):
                resultat = await resultat
            audio = resultat
        else:
            audio = await _appeler_edge_tts(texte)
    except SyntheseIndisponible:
        raise
    except Exception as exc:
        log.error("Synthèse impossible : %s", exc)
        raise SyntheseIndisponible("La synthèse vocale est temporairement indisponible.") from exc

    if not isinstance(audio, (bytes, bytearray)) or not audio:
        raise SyntheseIndisponible("La synthèse vocale n'a produit aucun son")
    log.info("Synthèse edge-tts terminée (%d octet(s), voix %s)", len(audio), settings.tts_voice)
    return bytes(audio)
