"""Configuration : variables d'environnement et fichier config/sources.yaml."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from dotenv import load_dotenv

from .utils import clean_url

load_dotenv()

VALID_TYPES = {"html", "rss", "playwright", "kaggle_api"}
ROOT = Path(__file__).resolve().parent.parent

# 10 Mo : limite d'upload pour les PDF et les extraits audio.
DIX_MO = 10 * 1024 * 1024


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "oui", "on"}


def _int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _liste(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


class Settings:
    def __init__(self) -> None:
        # Base de données (SQLite en local, MySQL via DATABASE_URL en production)
        self.database_url = os.getenv("DATABASE_URL", "sqlite:///dic_veille.db")
        self.sources_file = os.getenv("SOURCES_FILE", str(ROOT / "config" / "sources.yaml"))

        # Gemini : extraction des annonces, puis génération des réponses (étapes suivantes)
        self.gemini_api_key = os.getenv("GEMINI_API_KEY", "")
        self.gemini_model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        self.llm_delay_seconds = float(os.getenv("LLM_DELAY_SECONDS", "4"))

        # Groq Whisper : transcription de la voix (STT), fournisseur gratuit principal
        # Clé : https://console.groq.com/keys
        self.groq_api_key = os.getenv("GROQ_API_KEY", "")
        self.groq_whisper_model = os.getenv("GROQ_WHISPER_MODEL", "whisper-large-v3-turbo")
        # OPENAI_API_KEY reste optionnelle (ancien fournisseur STT, non utilisé par défaut)
        self.openai_api_key = os.getenv("OPENAI_API_KEY", "")

        # Synthèse vocale gratuite (TTS) via edge-tts
        self.tts_engine = os.getenv("TTS_ENGINE", "edge-tts")
        self.tts_voice = os.getenv("TTS_VOICE", "fr-FR-DeniseNeural")

        # Veille
        self.kaggle_username = os.getenv("KAGGLE_USERNAME", "")
        self.kaggle_key = os.getenv("KAGGLE_KEY", "")
        self.contact_email = os.getenv("CONTACT_EMAIL", "")
        self.request_delay = float(os.getenv("REQUEST_DELAY_SECONDS", "3"))
        self.scheduler_enabled = _bool("SCHEDULER_ENABLED", True)
        self.scheduler_tick_minutes = int(os.getenv("SCHEDULER_TICK_MINUTES", "60"))

        # Jetons : aucune valeur par défaut, à définir dans l'environnement
        self.scrape_token = os.getenv("SCRAPE_TOKEN", "")
        self.admin_token = os.getenv("ADMIN_TOKEN", "")

        # API : CORS restreint par défaut au site du club
        self.cors_origins = _liste("CORS_ORIGINS", "https://dicsite.onrender.com")

        # Embeddings et ChromaDB (MySQL reste la source de vérité)
        self.vectorstore_enabled = _bool("ENABLE_VECTORSTORE", False)
        self.chroma_path = os.getenv("CHROMA_PATH", "./chroma_data")
        self.embedding_model = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
        self.chroma_collection_documents = os.getenv("CHROMA_COLLECTION_DOCUMENTS", "dic_documents")
        self.chroma_collection_opportunities = os.getenv("CHROMA_COLLECTION_OPPORTUNITIES", "dic_opportunities")

        # Limites d'upload et de débit (utilisées à partir des étapes suivantes)
        self.max_pdf_bytes = _int("MAX_PDF_BYTES", DIX_MO)
        self.max_audio_bytes = _int("MAX_AUDIO_BYTES", DIX_MO)
        self.chat_rate_limit = os.getenv("CHAT_RATE_LIMIT", "30/minute")
        self.chat_voice_rate_limit = os.getenv("CHAT_VOICE_RATE_LIMIT", "10/minute")

        # Journalisation
        self.log_level = os.getenv("LOG_LEVEL", "INFO")


settings = Settings()


@dataclass
class SourceConfig:
    name: str
    type: str
    urls: list[str] = field(default_factory=list)
    category_hint: str = "autre"
    frequency_hours: float = 24
    max_chars: int = 20000
    enabled: bool = True
    wait_selector: str | None = None


def load_sources(path: str | None = None) -> list[SourceConfig]:
    path = path or settings.sources_file
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    defaults = data.get("defaults", {}) or {}
    sources: list[SourceConfig] = []
    for raw in data.get("sources", []) or []:
        merged = {**defaults, **raw}
        name = merged.get("name")
        type_ = merged.get("type")
        urls = merged.get("urls") or merged.get("url") or []
        if isinstance(urls, str):
            urls = [urls]
        urls = [u for u in (clean_url(u) for u in urls) if u]
        if not name or type_ not in VALID_TYPES or not urls:
            raise ValueError(
                f"Source invalide dans {path} : {raw!r}. "
                f"Il faut un 'name', un 'type' parmi {sorted(VALID_TYPES)} et une 'url'."
            )
        sources.append(
            SourceConfig(
                name=name,
                type=type_,
                urls=urls,
                category_hint=merged.get("category_hint", "autre"),
                frequency_hours=float(merged.get("frequency_hours", 24)),
                max_chars=int(merged.get("max_chars", 20000)),
                enabled=bool(merged.get("enabled", True)),
                wait_selector=merged.get("wait_selector"),
            )
        )
    return sources
