"""Transcription audio : validation du fichier puis appel à OpenAI Whisper."""
from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Callable
from pathlib import Path

from ..config import settings

log = logging.getLogger("dic.stt")

FORMATS_AUTORISES = {"wav", "mp3", "webm"}
TYPES_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "webm": "audio/webm",
}

# Client injectable : (contenu, nom_fichier) -> texte, pour les tests sans réseau.
_client: Callable[[bytes, str], str] | None = None


class AudioInvalide(ValueError):
    """Fichier audio vide, trop volumineux ou d'un format non autorisé."""


class TranscriptionIndisponible(Exception):
    """Whisper est absent ou en panne : l'API doit répondre 503, sans planter."""


def definir_client(client: Callable[[bytes, str], str] | None) -> None:
    """Injecte un faux Whisper (tests) ou rétablit l'appel réel (None)."""
    global _client
    _client = client


def extension_audio(nom_fichier: str | None) -> str:
    return Path(nom_fichier or "").suffix.lower().lstrip(".")


def valider_audio(contenu: bytes, nom_fichier: str | None) -> str:
    """Vérifie taille, fichier non vide et format. Retourne l'extension acceptée."""
    if not contenu:
        raise AudioInvalide("Le fichier audio est vide")
    if len(contenu) > settings.max_audio_bytes:
        raise AudioInvalide(
            f"Fichier trop volumineux ({len(contenu)} octets, maximum {settings.max_audio_bytes} octets)"
        )
    extension = extension_audio(nom_fichier)
    if extension not in FORMATS_AUTORISES:
        raise AudioInvalide("Format audio non autorisé : seuls wav, mp3 et webm sont acceptés")
    return extension


def _appeler_whisper(contenu: bytes, nom_fichier: str) -> str:
    if not settings.openai_api_key:
        raise TranscriptionIndisponible("OPENAI_API_KEY manquante (voir .env.example)")
    from openai import OpenAI

    extension = extension_audio(nom_fichier) or "wav"
    tampon = io.BytesIO(contenu)
    tampon.name = nom_fichier or f"audio.{extension}"
    try:
        client = OpenAI(api_key=settings.openai_api_key)
        resultat = client.audio.transcriptions.create(
            model=settings.whisper_model,
            file=tampon,
            language="fr",
        )
    except TranscriptionIndisponible:
        raise
    except Exception as exc:
        raise TranscriptionIndisponible("Erreur de l'API OpenAI Whisper") from exc
    return (getattr(resultat, "text", None) or "").strip()


def transcrire(contenu: bytes, nom_fichier: str) -> str:
    """Transcrit l'audio en français (appel bloquant)."""
    try:
        if _client is not None:
            texte = _client(contenu, nom_fichier)
        else:
            texte = _appeler_whisper(contenu, nom_fichier)
    except TranscriptionIndisponible:
        raise
    except Exception as exc:
        log.error("Transcription impossible : %s", exc)
        raise TranscriptionIndisponible("La transcription vocale est temporairement indisponible.") from exc
    return (texte or "").strip()


async def transcrire_async(contenu: bytes, nom_fichier: str) -> str:
    """Version non bloquante : Whisper part dans un thread."""
    texte = await asyncio.to_thread(transcrire, contenu, nom_fichier)
    log.info("Transcription Whisper terminée (%d caractère(s))", len(texte))
    return texte
