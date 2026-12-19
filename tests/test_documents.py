"""Tests de l'étape 2 : PDF, découpage, embeddings factices, ingestion (sans réseau)."""
from __future__ import annotations

import asyncio
import hashlib

import pymupdf
import pytest
from sqlalchemy import select

from app.config import DIX_MO, settings
from app.db import Document, DocumentChunk, session_scope
from app.documents.chunker import (
    TAILLE_CIBLE,
    TAILLE_MAX,
    TAILLE_MIN,
    TAUX_CHEVAUCHEMENT,
    compter_tokens,
    decouper_pages,
)
from app.documents.pdf_loader import PdfInvalide, PdfTropVolumineux, extraire_pdf, sha256_fichier
from app.documents.service import ingerer_pdf, reindexer_documents, supprimer_document_complet
from app.rag.embeddings import definir_encodeur, encoder_async
from app.vectorstore import DocumentVectorStore


class EncodeurFactice:
    """Vecteurs déterministes, sans télécharger paraphrase-multilingual-MiniLM-L12-v2."""

    def __init__(self) -> None:
        self.appels = 0

    def encoder(self, textes: list[str]) -> list[list[float]]:
        self.appels += 1
        vecteurs = []
        for texte in textes:
            graine = sum(texte.encode("utf-8")) or 1
            vecteurs.append([((graine * (i + 3)) % 97) / 97.0 for i in range(8)])
        return vecteurs


def pdf_avec_pages(*textes: str) -> bytes:
    document = pymupdf.open()
    for texte in textes:
        page = document.new_page()
        page.insert_textbox(page.rect + (36, 36, -36, -36), texte, fontsize=11)
    contenu = document.tobytes()
    document.close()
    return contenu


def _magasin(tmp_path, encodeur: EncodeurFactice) -> DocumentVectorStore:
    return DocumentVectorStore(
        chemin=str(tmp_path / "chroma"),
        nom_collection="dic_documents",
        encodeur=encodeur,
    )


def _texte_tokens(n: int, prefixe: str = "mot") -> str:
    return " ".join(f"{prefixe}{i}" for i in range(n))


def _chevauchement(premier: str, second: str) -> float:
    a = premier.split()
    b = second.split()
    meilleur = 0
    for k in range(1, min(len(a), len(b)) + 1):
        if a[-k:] == b[:k]:
            meilleur = k
    return meilleur / max(len(a), 1)


# ---------- PDF ----------
def test_extraction_pdf_page_par_page():
    contenu = pdf_avec_pages("Le DIC forme les etudiants.", "Deuxieme page du club.")
    extrait = extraire_pdf(contenu)
    assert extrait["nb_pages"] == 2
    assert "DIC" in extrait["pages"][0]["texte"]
    assert "Deuxieme page" in extrait["pages"][1]["texte"]
    assert sha256_fichier(contenu) == hashlib.sha256(contenu).hexdigest()


def test_pdf_invalide_est_rejete():
    with pytest.raises(PdfInvalide):
        extraire_pdf(b"ceci n'est pas un pdf")


def test_pdf_trop_volumineux_est_rejete():
    trop_gros = b"%PDF-1.4\n" + b"x" * (DIX_MO + 1)
    with pytest.raises(PdfTropVolumineux):
        extraire_pdf(trop_gros)
    assert settings.max_pdf_bytes == DIX_MO


# ---------- chunker ----------
def test_chunker_tailles_chevauchement_et_pages():
    pages = [
        {"page_number": 1, "texte": _texte_tokens(900, "alpha")},
        {"page_number": 2, "texte": _texte_tokens(900, "beta")},
    ]
    chunks = decouper_pages(pages)
    assert len(chunks) >= 3
    assert chunks[0]["page_number"] == 1
    assert chunks[-1]["page_number"] == 2

    for chunk in chunks[:-1]:
        n = compter_tokens(chunk["content"])
        assert TAILLE_MIN <= n <= TAILLE_MAX
        assert n == TAILLE_CIBLE

    for i in range(len(chunks) - 1):
        taux = _chevauchement(chunks[i]["content"], chunks[i + 1]["content"])
        assert 0.10 <= taux <= 0.15
        assert abs(taux - TAUX_CHEVAUCHEMENT) < 0.02


def test_chunker_document_court_garde_la_page():
    chunks = decouper_pages([{"page_number": 3, "texte": "Court texte du DIC."}])
    assert len(chunks) == 1
    assert chunks[0]["page_number"] == 3
    assert chunks[0]["chunk_index"] == 0


# ---------- embeddings ----------
def test_encoder_async_utilise_l_encodeur_injecte():
    faux = EncodeurFactice()
    definir_encodeur(faux)
    try:
        vecteurs = asyncio.run(encoder_async(["bonjour", "dic"]))
        assert len(vecteurs) == 2 and len(vecteurs[0]) == 8
        assert faux.appels == 1
    finally:
        definir_encodeur(None)


# ---------- ingestion ----------
def test_ingestion_ajout_dedoublonnage_suppression_et_reindex(tmp_path):
    encodeur = EncodeurFactice()
    magasin = _magasin(tmp_path, encodeur)
    pdf = pdf_avec_pages("Reglement du Digital Innovation Club.", "Les ateliers ont lieu le samedi.")

    premier = ingerer_pdf(pdf, "reglement.pdf", store=magasin)
    assert premier["status"] == "created"
    assert premier["nb_pages"] == 2
    assert premier["nb_chunks"] >= 1
    assert magasin.compter() == premier["nb_chunks"]
    appels_apres_creation = encodeur.appels

    with session_scope() as session:
        docs = session.scalars(select(Document)).all()
        chunks = session.scalars(select(DocumentChunk)).all()
        assert len(docs) == 1 and docs[0].hash == premier["hash"]
        assert len(chunks) == premier["nb_chunks"]

    doublon = ingerer_pdf(pdf, "copie.pdf", store=magasin)
    assert doublon["status"] == "duplicate"
    assert doublon["document_id"] == premier["document_id"]
    assert "pas retraité" in doublon["message"]
    assert encodeur.appels == appels_apres_creation  # pas de nouveau calcul
    with session_scope() as session:
        assert len(session.scalars(select(Document)).all()) == 1
    assert magasin.compter() == premier["nb_chunks"]

    meta = magasin.collection.get(include=["metadatas"])["metadatas"][0]
    assert meta["nom"] == "reglement.pdf"
    assert meta["document_id"] == premier["document_id"]
    assert "page_number" in meta and "chunk_index" in meta and "ajoute_le" in meta

    magasin.vider()
    assert magasin.compter() == 0
    restaures = reindexer_documents(store=magasin)
    assert restaures == premier["nb_chunks"]
    assert magasin.compter() == premier["nb_chunks"]

    assert supprimer_document_complet(premier["document_id"], store=magasin) is True
    assert supprimer_document_complet(premier["document_id"], store=magasin) is False
    with session_scope() as session:
        assert session.scalars(select(Document)).all() == []
        assert session.scalars(select(DocumentChunk)).all() == []
    assert magasin.compter() == 0
