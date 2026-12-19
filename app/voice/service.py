"""Flux vocal : validation, Groq Whisper, pipeline RAG, puis synthèse edge-tts."""
from __future__ import annotations

import base64
import logging

from ..rag.service import repondre
from .stt import transcrire_async, valider_audio
from .tts import synthetiser

log = logging.getLogger("dic.voice")


class TranscriptionVide(ValueError):
    """Whisper n'a rien transcrit : la question ne peut pas être traitée."""


async def repondre_vocal(contenu: bytes, nom_fichier: str, session_id: str) -> dict:
    """Enchaîne le flux 3 et retourne transcript, réponse, sources et audio MP3 en base64."""
    valider_audio(contenu, nom_fichier)
    transcript = await transcrire_async(contenu, nom_fichier)
    if not transcript:
        raise TranscriptionVide("La transcription est vide")

    rag = await repondre(transcript, session_id)
    audio = await synthetiser(rag["answer"])
    log.info("Réponse vocale prête pour la session %s", session_id)
    return {
        "transcript": transcript,
        "answer": rag["answer"],
        "sources": rag["sources"],
        "audio_base64": base64.b64encode(audio).decode("ascii"),
        "audio_mime_type": "audio/mpeg",
    }
