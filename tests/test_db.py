"""Tests des nouvelles tables et opérations de l'étape 1 (SQLite, sans réseau)."""
import hashlib

from sqlalchemy import inspect, select, text

from app import db
from app.db import (
    Conversation,
    Document,
    DocumentChunk,
    Opportunity,
    SourceRun,
    creer_document,
    derniers_echanges,
    enregistrer_echange,
    session_scope,
    supprimer_document,
    trouver_document_par_hash,
)


def _hash(contenu: bytes) -> str:
    return hashlib.sha256(contenu).hexdigest()


def test_tables_existantes_et_nouvelles_sont_creees():
    noms = set(inspect(db.engine).get_table_names())
    assert {"opportunities", "source_runs", "documents", "document_chunks", "conversations"} <= noms
    colonnes_opp = {c["name"] for c in inspect(db.engine).get_columns("opportunities")}
    colonnes_runs = {c["name"] for c in inspect(db.engine).get_columns("source_runs")}
    assert {"id", "fingerprint", "title", "status"} <= colonnes_opp
    assert {"id", "source", "run_at", "status"} <= colonnes_runs


def test_deduplication_par_hash():
    empreinte = _hash(b"reglement-dic.pdf")
    chunks = [{"chunk_index": 0, "page_number": 1, "content": "Le DIC accueille les etudiants."}]
    with session_scope() as session:
        assert trouver_document_par_hash(session, empreinte) is None
        doc = creer_document(
            session, nom="reglement-dic.pdf", hash_sha256=empreinte, nb_pages=1, chunks=chunks
        )
        assert doc.id is not None
        retrouve = trouver_document_par_hash(session, empreinte)
        assert retrouve is not None and retrouve.nom == "reglement-dic.pdf"

    with session_scope() as session:
        try:
            creer_document(
                session, nom="copie.pdf", hash_sha256=empreinte, nb_pages=1, chunks=chunks
            )
            raise AssertionError("un second document avec le même hash aurait dû être refusé")
        except ValueError as exc:
            assert "empreinte" in str(exc)
        assert session.scalar(select(Document).where(Document.hash == empreinte)) is not None
        assert len(session.scalars(select(Document)).all()) == 1


def test_suppression_en_cascade_des_chunks():
    empreinte = _hash(b"guide.pdf")
    chunks = [
        {"chunk_index": 0, "page_number": 1, "content": "Page un"},
        {"chunk_index": 1, "page_number": 2, "content": "Page deux"},
    ]
    with session_scope() as session:
        doc = creer_document(session, nom="guide.pdf", hash_sha256=empreinte, nb_pages=2, chunks=chunks)
        document_id = doc.id
        assert len(session.scalars(select(DocumentChunk)).all()) == 2

    with session_scope() as session:
        assert supprimer_document(session, document_id) is True
        assert supprimer_document(session, document_id) is False

    with session_scope() as session:
        assert session.get(Document, document_id) is None
        assert session.scalars(select(DocumentChunk)).all() == []


def test_cascade_sql_supprime_aussi_les_chunks():
    """Vérifie la contrainte ON DELETE CASCADE au niveau SQL, pas seulement l'ORM."""
    empreinte = _hash(b"sql-cascade.pdf")
    with session_scope() as session:
        doc = creer_document(
            session,
            nom="sql-cascade.pdf",
            hash_sha256=empreinte,
            nb_pages=1,
            chunks=[{"chunk_index": 0, "page_number": 1, "content": "Texte"}],
        )
        document_id = doc.id

    with session_scope() as session:
        session.execute(text("DELETE FROM documents WHERE id = :id"), {"id": document_id})

    with session_scope() as session:
        restants = session.scalars(
            select(DocumentChunk).where(DocumentChunk.document_id == document_id)
        ).all()
        assert restants == []


def test_historique_limite_aux_cinq_derniers_echanges():
    with session_scope() as session:
        for i in range(7):
            enregistrer_echange(
                session,
                session_id="session-a",
                question=f"Question {i}",
                reponse=f"Reponse {i}",
                sources=[{"titre": f"source-{i}"}],
            )
        enregistrer_echange(
            session,
            session_id="session-b",
            question="Autre session",
            reponse="Ignoree",
            sources=[],
        )

    with session_scope() as session:
        historique = derniers_echanges(session, "session-a")
        assert [e.question for e in historique] == [
            "Question 2",
            "Question 3",
            "Question 4",
            "Question 5",
            "Question 6",
        ]
        assert historique[0].sources == [{"titre": "source-2"}]
        autre = derniers_echanges(session, "session-b")
        assert len(autre) == 1 and autre[0].question == "Autre session"
        assert session.scalars(select(Conversation)).all()  # les 8 échanges restent stockés
        assert len(session.scalars(select(Conversation)).all()) == 8


def test_modeles_veille_toujours_importables():
    assert Opportunity.__tablename__ == "opportunities"
    assert SourceRun.__tablename__ == "source_runs"
