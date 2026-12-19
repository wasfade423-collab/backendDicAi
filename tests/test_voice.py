"""Tests de l'étape 4 : validation audio, Groq Whisper et POST /chat/voice (sans réseau)."""
from __future__ import annotations

import base64

import chromadb
import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.config import DIX_MO, settings
from app.db import Conversation, session_scope
from app.rag.embeddings import definir_encodeur
from app.rag.generator import definir_client
from app.rag.retriever import definir_collections
from app.voice.stt import (
    AudioInvalide,
    TranscriptionIndisponible,
    URL_GROQ_TRANSCRIPTIONS,
    definir_client as definir_whisper,
    transcrire,
    valider_audio,
)
from app.voice.tts import SyntheseIndisponible, definir_synthetiseur


class EncodeurFactice:
    MOTS = ("hackathon", "reglement", "atelier", "ctf", "dic")

    def encoder(self, textes: list[str]) -> list[list[float]]:
        vecteurs = []
        for texte in textes:
            bas = (texte or "").lower()
            vec = [1.0 if mot in bas else 0.0 for mot in self.MOTS]
            if sum(vec) == 0:
                vec = [0.1] * len(self.MOTS)
            vecteurs.append(vec)
        return vecteurs


def _collections(tmp_path):
    client = chromadb.PersistentClient(path=str(tmp_path / "chroma_voice"))
    docs = client.get_or_create_collection("dic_documents", metadata={"hnsw:space": "cosine"})
    opps = client.get_or_create_collection("dic_opportunities", metadata={"hnsw:space": "cosine"})
    return docs, opps


def _indexer_reglement(collection, encodeur) -> None:
    texte = "Le reglement dic impose une cotisation annuelle."
    collection.add(
        ids=["doc-1"],
        documents=[texte],
        embeddings=encodeur.encoder([texte]),
        metadatas=[
            {
                "nom": "reglement.pdf",
                "page_number": 1,
                "ajoute_le": "2026-12-01T00:00:00",
                "document_id": 1,
                "chunk_index": 0,
            }
        ],
    )


@pytest.fixture
def voice_pret(tmp_path, monkeypatch):
    encodeur = EncodeurFactice()
    definir_encodeur(encodeur)
    docs, opps = _collections(tmp_path)
    definir_collections(docs, opps)
    monkeypatch.setattr(settings, "scheduler_enabled", False)
    monkeypatch.setattr("app.main.init_db", lambda url=None: None)
    yield {"encodeur": encodeur, "docs": docs, "opps": opps}
    definir_encodeur(None)
    definir_collections(None, None)
    definir_client(None)
    definir_whisper(None)
    definir_synthetiseur(None)


def _client():
    from app.main import app

    return TestClient(app)


def _post_voice(client, nom: str, contenu: bytes, session_id: str = "voix-1", mime: str = "audio/wav"):
    return client.post(
        "/chat/voice",
        data={"session_id": session_id},
        files={"audio": (nom, contenu, mime)},
    )


# ---------- validation ----------
@pytest.mark.parametrize("nom", ["question.wav", "question.mp3", "question.webm"])
def test_formats_audio_autorises(nom):
    assert valider_audio(b"abc", nom) == nom.split(".")[-1]


def test_format_invalide_est_rejete():
    with pytest.raises(AudioInvalide, match="wav, mp3 et webm"):
        valider_audio(b"abc", "question.ogg")


def test_fichier_vide_est_rejete():
    with pytest.raises(AudioInvalide, match="vide"):
        valider_audio(b"", "question.wav")


def test_fichier_trop_volumineux_est_rejete():
    with pytest.raises(AudioInvalide, match="volumineux"):
        valider_audio(b"x" * (DIX_MO + 1), "question.wav")
    assert settings.max_audio_bytes == DIX_MO


# ---------- POST /chat/voice ----------
def test_chat_voice_flux_complet(voice_pret):
    _indexer_reglement(voice_pret["docs"], voice_pret["encodeur"])
    definir_whisper(lambda contenu, nom: "Que dit le reglement dic ?")
    definir_client(lambda prompt: "Le règlement du DIC prévoit une cotisation annuelle.")
    faux_mp3 = b"ID3fake-mp3-bytes"
    definir_synthetiseur(lambda texte: faux_mp3)

    with _client() as client:
        reponse = _post_voice(client, "question.wav", b"RIFF-fake-wav")
    assert reponse.status_code == 200
    corps = reponse.json()
    assert corps["transcript"] == "Que dit le reglement dic ?"
    assert "cotisation" in corps["answer"]
    assert corps["sources"] == [{"titre": "reglement.pdf", "url": "", "type": "document"}]
    assert corps["audio_mime_type"] == "audio/mpeg"
    assert base64.b64decode(corps["audio_base64"]) == faux_mp3

    with session_scope() as session:
        echange = session.scalars(select(Conversation)).one()
        assert echange.session_id == "voix-1"
        assert echange.question == "Que dit le reglement dic ?"
        assert echange.sources == corps["sources"]


def test_chat_voice_transcription_vide(voice_pret):
    definir_whisper(lambda contenu, nom: "   ")
    definir_synthetiseur(lambda texte: b"ID3")
    with _client() as client:
        reponse = _post_voice(client, "question.mp3", b"fake-mp3", mime="audio/mpeg")
    assert reponse.status_code == 400
    with session_scope() as session:
        assert session.scalars(select(Conversation)).all() == []


def test_chat_voice_panne_whisper(voice_pret):
    def whisper_en_panne(contenu, nom):
        raise TranscriptionIndisponible("Whisper simulé en panne")

    definir_whisper(whisper_en_panne)
    with _client() as client:
        reponse = _post_voice(client, "question.webm", b"fake-webm", mime="audio/webm")
        sante = client.get("/health")
    assert reponse.status_code == 503
    assert sante.status_code == 200


def test_chat_voice_panne_edge_tts(voice_pret):
    _indexer_reglement(voice_pret["docs"], voice_pret["encodeur"])
    definir_whisper(lambda contenu, nom: "Que dit le reglement dic ?")
    definir_client(lambda prompt: "Le règlement du DIC prévoit une cotisation annuelle.")

    def tts_en_panne(texte):
        raise SyntheseIndisponible("edge-tts simulé en panne")

    definir_synthetiseur(tts_en_panne)
    with _client() as client:
        reponse = _post_voice(client, "question.wav", b"RIFF-fake-wav")
        sante = client.get("/health")
    assert reponse.status_code == 503
    assert sante.status_code == 200


def test_chat_voice_rejette_un_format_invalide(voice_pret):
    definir_whisper(lambda contenu, nom: "ne doit pas etre appele")
    with _client() as client:
        reponse = _post_voice(client, "question.ogg", b"fake-ogg", mime="audio/ogg")
    assert reponse.status_code == 400


# ---------- Groq Whisper (mocks httpx, sans réseau) ----------
class _ReponseGroq:
    def __init__(self, payload, status_code: int = 200):
        self._payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            requete = httpx.Request("POST", URL_GROQ_TRANSCRIPTIONS)
            reponse = httpx.Response(self.status_code, request=requete)
            raise httpx.HTTPStatusError("erreur Groq", request=requete, response=reponse)

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        return self._payload


def test_groq_whisper_transcrit_en_francais(monkeypatch):
    definir_whisper(None)
    monkeypatch.setattr(settings, "groq_api_key", "cle-groq-test")
    monkeypatch.setattr(settings, "groq_whisper_model", "whisper-large-v3-turbo")
    appels = {}

    def faux_post(url, **kwargs):
        appels["url"] = url
        appels["kwargs"] = kwargs
        return _ReponseGroq({"text": "  Bonjour le DIC  "})

    monkeypatch.setattr("app.voice.stt.httpx.post", faux_post)
    texte = transcrire(b"RIFF-fake-wav", "question.wav")
    assert texte == "Bonjour le DIC"
    assert appels["url"] == URL_GROQ_TRANSCRIPTIONS
    assert appels["kwargs"]["headers"]["Authorization"] == "Bearer cle-groq-test"
    assert appels["kwargs"]["data"]["model"] == "whisper-large-v3-turbo"
    assert appels["kwargs"]["data"]["language"] == "fr"
    nom, contenu, mime = appels["kwargs"]["files"]["file"]
    assert nom == "question.wav"
    assert contenu == b"RIFF-fake-wav"
    assert mime == "audio/wav"


def test_groq_whisper_sans_cle_est_indisponible(monkeypatch):
    definir_whisper(None)
    monkeypatch.setattr(settings, "groq_api_key", "")
    with pytest.raises(TranscriptionIndisponible, match="GROQ_API_KEY"):
        transcrire(b"RIFF-fake-wav", "question.wav")


def test_groq_whisper_erreur_http(monkeypatch):
    definir_whisper(None)
    monkeypatch.setattr(settings, "groq_api_key", "cle-groq-test")
    monkeypatch.setattr(
        "app.voice.stt.httpx.post",
        lambda url, **kwargs: _ReponseGroq({"error": "nope"}, status_code=503),
    )
    with pytest.raises(TranscriptionIndisponible, match="Groq Whisper"):
        transcrire(b"RIFF-fake-wav", "question.wav")


def test_groq_whisper_delai_depasse(monkeypatch):
    definir_whisper(None)
    monkeypatch.setattr(settings, "groq_api_key", "cle-groq-test")

    def timeout(url, **kwargs):
        raise httpx.TimeoutException("trop lent")

    monkeypatch.setattr("app.voice.stt.httpx.post", timeout)
    with pytest.raises(TranscriptionIndisponible, match="Délai"):
        transcrire(b"RIFF-fake-wav", "question.wav")


def test_groq_whisper_reponse_inattendue(monkeypatch):
    definir_whisper(None)
    monkeypatch.setattr(settings, "groq_api_key", "cle-groq-test")
    monkeypatch.setattr(
        "app.voice.stt.httpx.post",
        lambda url, **kwargs: _ReponseGroq(["pas-un-objet"]),
    )
    with pytest.raises(TranscriptionIndisponible, match="inattendue"):
        transcrire(b"RIFF-fake-wav", "question.wav")
