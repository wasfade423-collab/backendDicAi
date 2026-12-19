"""Tests de l'étape 5 : admin, sécurité, débit, CORS et Swagger (sans réseau)."""
from __future__ import annotations

from datetime import datetime

import chromadb
import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import DIX_MO, settings
from app.db import Document, DocumentChunk, Opportunity, session_scope
from app.rag.embeddings import definir_encodeur
from app.rag.generator import definir_client
from app.rag.retriever import definir_collections
from app.security import reset_limiteur
from app.vectorstore import (
    DocumentVectorStore,
    OpportunityVectorStore,
    definir_document_store,
    definir_opportunity_store,
)
from app.voice.stt import definir_client as definir_whisper
from app.voice.tts import definir_synthetiseur

ADMIN = "jeton-admin-test"
SCRAPE = "jeton-scrape-test"


class EncodeurFactice:
    def encoder(self, textes: list[str]) -> list[list[float]]:
        vecteurs = []
        for texte in textes:
            graine = sum((texte or "x").encode("utf-8")) or 1
            vecteurs.append([((graine * (i + 3)) % 97) / 97.0 for i in range(8)])
        return vecteurs


def pdf_simple(texte: str = "Reglement du DIC") -> bytes:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), texte)
    contenu = document.tobytes()
    document.close()
    return contenu


def _client():
    from app.main import app

    return TestClient(app)


@pytest.fixture
def api_prete(tmp_path, monkeypatch):
    encodeur = EncodeurFactice()
    definir_encodeur(encodeur)
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_admin"))
    docs = DocumentVectorStore(client=client, encodeur=encodeur, nom_collection="dic_documents")
    opps = OpportunityVectorStore(client=client, encodeur=encodeur, nom_collection="dic_opportunities")
    definir_document_store(docs)
    definir_opportunity_store(opps)
    definir_collections(docs.collection, opps.collection)
    monkeypatch.setattr(settings, "scheduler_enabled", False)
    monkeypatch.setattr(settings, "admin_token", ADMIN)
    monkeypatch.setattr(settings, "scrape_token", SCRAPE)
    monkeypatch.setattr("app.main.init_db", lambda url=None: None)
    reset_limiteur()
    yield {"docs": docs, "opps": opps, "encodeur": encodeur}
    definir_encodeur(None)
    definir_collections(None, None)
    definir_document_store(None)
    definir_opportunity_store(None)
    definir_client(None)
    definir_whisper(None)
    definir_synthetiseur(None)
    reset_limiteur()


def _auth(token: str | None = ADMIN) -> dict:
    return {"X-Admin-Token": token} if token is not None else {}


def test_admin_refuse_jeton_absent_invalide_et_accepte_le_bon(api_prete):
    with _client() as client:
        absent = client.get("/admin/documents")
        invalide = client.get("/admin/documents", headers=_auth("mauvais"))
        ok = client.get("/admin/documents", headers=_auth())
    assert absent.status_code == 401
    assert invalide.status_code == 403
    assert ok.status_code == 200
    assert ok.json() == []


def test_admin_upload_doublon_et_rejets(api_prete):
    pdf = pdf_simple()
    with _client() as client:
        premier = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("reglement.pdf", pdf, "application/pdf")},
        )
        doublon = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("copie.pdf", pdf, "application/pdf")},
        )
        invalide = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("notes.txt", b"pas un pdf", "text/plain")},
        )
        trop_gros = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("gros.pdf", b"%PDF-1.4\n" + b"x" * (DIX_MO + 1), "application/pdf")},
        )
    assert premier.status_code == 200
    corps = premier.json()
    assert corps["deja_existant"] is False
    assert corps["nom"] == "reglement.pdf"
    assert corps["nb_pages"] == 1
    assert corps["nb_chunks"] >= 1
    assert doublon.status_code == 200
    assert doublon.json()["deja_existant"] is True
    assert doublon.json()["id"] == corps["id"]
    assert invalide.status_code == 400
    assert trop_gros.status_code == 413
    assert api_prete["docs"].compter() == corps["nb_chunks"]


def test_admin_liste_suppression_et_404(api_prete):
    pdf = pdf_simple("Guide des ateliers")
    with _client() as client:
        cree = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("guide.pdf", pdf, "application/pdf")},
        ).json()
        liste = client.get("/admin/documents", headers=_auth())
        supprime = client.delete(f"/admin/documents/{cree['id']}", headers=_auth())
        manquant = client.delete("/admin/documents/999", headers=_auth())
        liste_apres = client.get("/admin/documents", headers=_auth())
    assert liste.status_code == 200 and len(liste.json()) == 1
    assert supprime.status_code == 200
    assert manquant.status_code == 404
    assert liste_apres.json() == []
    with session_scope() as session:
        assert session.scalars(select(Document)).all() == []
        assert session.scalars(select(DocumentChunk)).all() == []
    assert api_prete["docs"].compter() == 0


def test_admin_reindex_depuis_mysql(api_prete):
    pdf = pdf_simple("Charte du club DIC")
    with session_scope() as session:
        session.add(
            Opportunity(
                fingerprint="f" * 64,
                content_hash="c" * 64,
                source="Tekbot",
                title="Hackathon IA",
                category="hackathon",
                description="Ouvert aux etudiants",
                url="https://exemple.org/h",
                status="open",
                first_seen_at=datetime(2026, 12, 1),
                last_seen_at=datetime(2026, 12, 1),
                updated_at=datetime(2026, 12, 1),
            )
        )
    with _client() as client:
        depot = client.post(
            "/admin/documents",
            headers=_auth(),
            files={"fichier": ("charte.pdf", pdf, "application/pdf")},
        ).json()
        api_prete["docs"].vider()
        api_prete["opps"].vider()
        assert api_prete["docs"].compter() == 0
        assert api_prete["opps"].compter() == 0
        reindex = client.post("/admin/reindex", headers=_auth())
    assert reindex.status_code == 200
    assert reindex.json()["documents"] == depot["nb_chunks"]
    assert reindex.json()["opportunites"] == 1
    assert api_prete["docs"].compter() == depot["nb_chunks"]
    assert api_prete["opps"].compter() == 1


def test_rate_limit_chat_par_session(api_prete, monkeypatch):
    monkeypatch.setattr(settings, "chat_rate_limit", "2/minute")
    definir_client(lambda prompt: "inutile")
    with _client() as client:
        a1 = client.post("/chat", json={"question": "Bonjour", "session_id": "sess-a"})
        a2 = client.post("/chat", json={"question": "Encore", "session_id": "sess-a"})
        a3 = client.post("/chat", json={"question": "Trop", "session_id": "sess-a"})
        b1 = client.post("/chat", json={"question": "Autre session", "session_id": "sess-b"})
    assert a1.status_code == 200 and a2.status_code == 200
    assert a3.status_code == 429
    assert a3.headers.get("Retry-After")
    assert "Trop de requêtes" in a3.json()["detail"]
    assert b1.status_code == 200


def test_rate_limit_chat_voice_par_session(api_prete, monkeypatch):
    monkeypatch.setattr(settings, "chat_voice_rate_limit", "1/minute")
    definir_whisper(lambda contenu, nom: "Bonjour")
    definir_synthetiseur(lambda texte: b"ID3fake")
    with _client() as client:
        premier = client.post(
            "/chat/voice",
            data={"session_id": "voix-a"},
            files={"audio": ("q.wav", b"RIFF", "audio/wav")},
        )
        trop = client.post(
            "/chat/voice",
            data={"session_id": "voix-a"},
            files={"audio": ("q.wav", b"RIFF", "audio/wav")},
        )
        autre = client.post(
            "/chat/voice",
            data={"session_id": "voix-b"},
            files={"audio": ("q.wav", b"RIFF", "audio/wav")},
        )
    assert premier.status_code == 200
    assert trop.status_code == 429
    assert trop.headers.get("Retry-After")
    assert autre.status_code == 200


def test_cors_origine_du_club_acceptee_autre_refusee(api_prete):
    with _client() as client:
        ok = client.get("/health", headers={"Origin": "https://dicsite.onrender.com"})
        refuse = client.get("/health", headers={"Origin": "https://evil.example"})
        preflight = client.options(
            "/chat",
            headers={
                "Origin": "https://dicsite.onrender.com",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "Content-Type",
            },
        )
    assert ok.headers.get("access-control-allow-origin") == "https://dicsite.onrender.com"
    assert refuse.headers.get("access-control-allow-origin") != "https://evil.example"
    assert preflight.headers.get("access-control-allow-origin") == "https://dicsite.onrender.com"


def test_swagger_openapi_docs_et_redoc(api_prete):
    with _client() as client:
        schema = client.get("/openapi.json")
        docs = client.get("/docs")
        redoc = client.get("/redoc")
    assert schema.status_code == 200
    data = schema.json()
    assert data["info"]["title"] == "DIC AI — API Backend"
    tags = {t["name"] for t in data.get("tags", [])}
    assert {"Chat", "Veille & Opportunités", "Administration", "Santé"} <= tags
    chemins = set(data["paths"])
    assert {
        "/chat",
        "/chat/voice",
        "/health",
        "/opportunities",
        "/sources/status",
        "/scrape/run",
        "/admin/documents",
        "/admin/documents/{document_id}",
        "/admin/reindex",
    } <= chemins
    schemes = data.get("components", {}).get("securitySchemes", {})
    noms = {s.get("name") for s in schemes.values()}
    assert "X-Admin-Token" in noms and "X-Scrape-Token" in noms
    assert docs.status_code == 200
    assert redoc.status_code == 200
