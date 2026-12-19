"""Tests de la configuration de l'étape 1 (sans réseau)."""
from app.config import DIX_MO, Settings


def test_valeurs_par_defaut_du_backend_complet(monkeypatch):
    for nom in (
        "DATABASE_URL",
        "GEMINI_API_KEY",
        "GEMINI_MODEL",
        "GROQ_API_KEY",
        "GROQ_WHISPER_MODEL",
        "OPENAI_API_KEY",
        "TTS_ENGINE",
        "TTS_VOICE",
        "SCRAPE_TOKEN",
        "ADMIN_TOKEN",
        "CORS_ORIGINS",
        "CHROMA_PATH",
        "EMBEDDING_MODEL",
        "CHROMA_COLLECTION_DOCUMENTS",
        "CHROMA_COLLECTION_OPPORTUNITIES",
        "MAX_PDF_BYTES",
        "MAX_AUDIO_BYTES",
        "CHAT_RATE_LIMIT",
        "CHAT_VOICE_RATE_LIMIT",
    ):
        monkeypatch.delenv(nom, raising=False)

    cfg = Settings()
    assert cfg.database_url.startswith("sqlite:")
    assert cfg.gemini_api_key == ""
    assert cfg.gemini_model == "gemini-2.5-flash"
    assert cfg.groq_api_key == ""
    assert cfg.groq_whisper_model == "whisper-large-v3-turbo"
    assert cfg.openai_api_key == ""
    assert cfg.tts_engine == "edge-tts"
    assert cfg.tts_voice == "fr-FR-DeniseNeural"
    assert cfg.scrape_token == ""
    assert cfg.admin_token == ""
    assert cfg.cors_origins == ["https://dicsite.onrender.com"]
    assert cfg.embedding_model == "paraphrase-multilingual-MiniLM-L12-v2"
    assert cfg.chroma_path == "./chroma_data"
    assert cfg.chroma_collection_documents == "dic_documents"
    assert cfg.chroma_collection_opportunities == "dic_opportunities"
    assert cfg.max_pdf_bytes == DIX_MO == 10 * 1024 * 1024
    assert cfg.max_audio_bytes == DIX_MO
    assert cfg.chat_rate_limit == "30/minute"
    assert cfg.chat_voice_rate_limit == "10/minute"


def test_aucune_cle_secrete_en_dur():
    """Les clés et jetons viennent uniquement de l'environnement, jamais du code source."""
    from pathlib import Path

    source = Path("app/config.py").read_text(encoding="utf-8")
    exemple = Path(".env.example").read_text(encoding="utf-8")
    assert "AIza" not in source and "sk-" not in source
    assert "GEMINI_API_KEY=" in exemple and "GROQ_API_KEY=" in exemple
    assert "OPENAI_API_KEY=" in exemple
    assert "SCRAPE_TOKEN=" in exemple and "ADMIN_TOKEN=" in exemple
    # Les lignes d'exemple des secrets sont vides : rien n'est livré en clair.
    for ligne in exemple.splitlines():
        if ligne.startswith(("GEMINI_API_KEY=", "GROQ_API_KEY=", "OPENAI_API_KEY=", "SCRAPE_TOKEN=", "ADMIN_TOKEN=")):
            assert ligne.split("=", 1)[1] == ""


def test_surcharge_par_variables_d_environnement(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "mysql+pymysql://dic:secret@localhost:3306/dic_ai?charset=utf8mb4")
    monkeypatch.setenv("GEMINI_API_KEY", "cle-gemini-test")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.0-flash")
    monkeypatch.setenv("GROQ_API_KEY", "cle-groq-test")
    monkeypatch.setenv("GROQ_WHISPER_MODEL", "whisper-large-v3")
    monkeypatch.setenv("OPENAI_API_KEY", "cle-openai-test")
    monkeypatch.setenv("TTS_VOICE", "fr-FR-HenriNeural")
    monkeypatch.setenv("SCRAPE_TOKEN", "jeton-scrape")
    monkeypatch.setenv("ADMIN_TOKEN", "jeton-admin")
    monkeypatch.setenv("CORS_ORIGINS", "https://dicsite.onrender.com,https://exemple.bj")
    monkeypatch.setenv("CHROMA_PATH", "/tmp/chroma")
    monkeypatch.setenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    monkeypatch.setenv("MAX_PDF_BYTES", "10485760")
    monkeypatch.setenv("CHAT_RATE_LIMIT", "12/minute")
    monkeypatch.setenv("CHAT_VOICE_RATE_LIMIT", "4/minute")

    cfg = Settings()
    assert cfg.database_url.startswith("mysql+pymysql://")
    assert cfg.gemini_api_key == "cle-gemini-test"
    assert cfg.gemini_model == "gemini-2.0-flash"
    assert cfg.groq_api_key == "cle-groq-test"
    assert cfg.groq_whisper_model == "whisper-large-v3"
    assert cfg.openai_api_key == "cle-openai-test"
    assert cfg.tts_voice == "fr-FR-HenriNeural"
    assert cfg.scrape_token == "jeton-scrape"
    assert cfg.admin_token == "jeton-admin"
    assert cfg.cors_origins == ["https://dicsite.onrender.com", "https://exemple.bj"]
    assert cfg.chroma_path == "/tmp/chroma"
    assert cfg.chat_rate_limit == "12/minute"
    assert cfg.chat_voice_rate_limit == "4/minute"


def test_routes_de_veille_toujours_enregistrees():
    from app.main import app

    chemins = {getattr(route, "path", None) for route in app.routes}
    assert {
        "/health",
        "/opportunities",
        "/sources/status",
        "/scrape/run",
        "/chat",
        "/chat/voice",
        "/admin/documents",
        "/admin/documents/{document_id}",
        "/admin/reindex",
    } <= chemins
