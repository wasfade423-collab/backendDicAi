"""Tests de l'étape 6 : fichiers de déploiement et health check (sans réseau)."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import settings

RACINE = Path(__file__).resolve().parent.parent


def _lire(nom: str) -> str:
    chemin = RACINE / nom
    assert chemin.is_file(), f"fichier manquant : {nom}"
    return chemin.read_text(encoding="utf-8")


def _variables_config() -> set[str]:
    """Toutes les variables lues par app/config.py (hors helpers internes)."""
    source = (RACINE / "app" / "config.py").read_text(encoding="utf-8")
    noms = set(re.findall(r'os\.getenv\("([A-Z0-9_]+)"', source))
    noms.update(re.findall(r'_(?:bool|int|liste)\("([A-Z0-9_]+)"', source))
    return noms


def _variables_exemple() -> set[str]:
    noms = set()
    for ligne in _lire(".env.example").splitlines():
        ligne = ligne.strip()
        if not ligne or ligne.startswith("#") or "=" not in ligne:
            continue
        noms.add(ligne.split("=", 1)[0])
    return noms


def test_dockerfile_image_legere_non_root_et_port():
    contenu = _lire("Dockerfile")
    assert "python:3.11-slim" in contenu
    assert "--no-cache-dir" in contenu
    assert "USER dic" in contenu
    assert "useradd" in contenu
    assert "${PORT:-8000}" in contenu
    assert "--workers 1" in contenu
    assert "uvicorn app.main:app" in contenu
    assert "--host 0.0.0.0" in contenu
    # PyTorch CPU uniquement : évite les paquets NVIDIA trop lourds pour Render gratuit.
    assert "https://download.pytorch.org/whl/cpu" in contenu
    assert "torch.version.cuda is None" in contenu
    assert contenu.index("whl/cpu") < contenu.index("-r requirements.txt")


def test_dockerignore_exclut_les_fichiers_locaux():
    contenu = _lire(".dockerignore")
    for motif in (".git", ".venv", ".env", "__pycache__", "chroma_data"):
        assert motif in contenu


def test_render_yaml_blueprint_gratuit():
    contenu = _lire("render.yaml")
    assert "type: web" in contenu
    assert "runtime: docker" in contenu
    assert "plan: free" in contenu
    assert "healthCheckPath: /health" in contenu
    for secret in ("DATABASE_URL", "GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "ADMIN_TOKEN", "SCRAPE_TOKEN"):
        assert secret in contenu
        # Chaque secret est déclaré sans valeur, à coller dans Render.
        bloc = contenu.split(f"key: {secret}", 1)[1].split("- key:", 1)[0]
        assert "sync: false" in bloc
    manquantes = _variables_config() - set(re.findall(r"key: ([A-Z0-9_]+)", contenu))
    assert not manquantes, f"variables absentes de render.yaml : {sorted(manquantes)}"
    assert "CORS_ORIGINS" in contenu
    assert "https://dicsite.onrender.com" in contenu


def test_docker_compose_mysql_et_backend():
    contenu = _lire("docker-compose.yml")
    assert "mysql:8.0" in contenu
    assert "backend:" in contenu
    assert "DATABASE_URL" in contenu
    assert "mysql+pymysql://" in contenu


def test_env_example_couvre_toute_la_config_sans_secret():
    manquantes = _variables_config() - _variables_exemple()
    assert not manquantes, f"variables absentes de .env.example : {sorted(manquantes)}"
    exemple = _lire(".env.example")
    for secret in ("GEMINI_API_KEY", "GROQ_API_KEY", "OPENAI_API_KEY", "SCRAPE_TOKEN", "ADMIN_TOKEN"):
        assert f"{secret}=" in exemple
        for ligne in exemple.splitlines():
            if ligne.startswith(f"{secret}="):
                assert ligne.split("=", 1)[1] == ""
    assert "AIza" not in exemple and "sk-" not in exemple


def test_health_rapide_et_fiable(monkeypatch):
    monkeypatch.setattr(settings, "scheduler_enabled", False)
    monkeypatch.setattr("app.main.init_db", lambda url=None: None)
    from app.main import app

    with TestClient(app) as client:
        reponse = client.get("/health")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["status"] == "ok"
    assert "scraping_en_cours" in corps
