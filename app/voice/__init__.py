"""Module voix : transcription Groq Whisper, synthèse edge-tts et chat vocal."""

from .service import repondre_vocal
from .stt import AudioInvalide, TranscriptionIndisponible, transcrire_async, valider_audio
from .tts import SyntheseIndisponible, synthetiser

__all__ = [
    "AudioInvalide",
    "SyntheseIndisponible",
    "TranscriptionIndisponible",
    "repondre_vocal",
    "synthetiser",
    "transcrire_async",
    "valider_audio",
]
