"""Transcription audio : validation du fichier puis appel à Groq Whisper."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from pathlib import Path

import httpx

from ..config import settings

log = logging.getLogger("dic.stt")

FORMATS_AUTORISES = {"wav", "mp3", "webm"}
TYPES_MIME = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "webm": "audio/webm",
}
# Endpoint OpenAI-compatible de Groq (STT gratuit).
URL_GROQ_TRANSCRIPTIONS = "https://api.groq.com/openai/v1/audio/transcriptions"
LANGUE_TRANSCRIPTION = "fr"
DELAI_GROQ_SECONDES = 60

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


def _fichier_multipart(contenu: bytes, nom_fichier: str) -> tuple[str, bytes, str]:
    """Prépare le triplet (nom, octets, type MIME) attendu par l'API Groq."""
    extension = extension_audio(nom_fichier) or "wav"
    nom = nom_fichier or f"audio.{extension}"
    mime = TYPES_MIME.get(extension, "application/octet-stream")
    return nom, contenu, mime


def _texte_transcription(payload: object) -> str:
    """Extrait le champ texte de la réponse JSON Groq."""
    if not isinstance(payload, dict):
        raise TranscriptionIndisponible("Réponse Groq Whisper inattendue")
    return (payload.get("text") or "").strip()


def _appeler_whisper(contenu: bytes, nom_fichier: str) -> str:
    """Envoie l'audio à Groq Whisper et retourne le texte transcrit."""
    if not settings.groq_api_key:
        raise TranscriptionIndisponible("GROQ_API_KEY manquante (voir .env.example)")
    nom, octets, mime = _fichier_multipart(contenu, nom_fichier)
    try:
        reponse = httpx.post(
            URL_GROQ_TRANSCRIPTIONS,
            headers={"Authorization": f"Bearer {settings.groq_api_key}"},
            files={"file": (nom, octets, mime)},
            data={"model": settings.groq_whisper_model, "language": LANGUE_TRANSCRIPTION},
            timeout=DELAI_GROQ_SECONDES,
        )
        reponse.raise_for_status()
        payload = reponse.json()
    except TranscriptionIndisponible:
        raise
    except httpx.TimeoutException as exc:
        raise TranscriptionIndisponible("Délai dépassé en appelant Groq Whisper") from exc
    except httpx.HTTPError as exc:
        raise TranscriptionIndisponible("Erreur de l'API Groq Whisper") from exc
    except (TypeError, ValueError) as exc:
        raise TranscriptionIndisponible("Réponse Groq Whisper inattendue") from exc
    return _texte_transcription(payload)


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
