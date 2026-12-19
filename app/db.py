"""Base de données : modèles SQLAlchemy et gestion des sessions."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import date, datetime

from sqlalchemy import Date, DateTime, ForeignKey, Integer, String, Text, create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship, sessionmaker
from sqlalchemy.types import JSON

from .config import settings
from .utils import utcnow


class Base(DeclarativeBase):
    pass


class Opportunity(Base):
    """Une annonce (hackathon, concours, formation...) trouvée sur une source."""

    __tablename__ = "opportunities"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    fingerprint: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    content_hash: Mapped[str] = mapped_column(String(64))
    source: Mapped[str] = mapped_column(String(100), index=True)
    title: Mapped[str] = mapped_column(String(500))
    category: Mapped[str] = mapped_column(String(30), index=True)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    url: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    location: Mapped[str | None] = mapped_column(String(255), nullable=True)
    start_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    end_date: Mapped[date | None] = mapped_column(Date, nullable=True)
    deadline: Mapped[date | None] = mapped_column(Date, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="open", index=True)  # open | expired
    first_seen_at: Mapped[datetime] = mapped_column(DateTime)
    last_seen_at: Mapped[datetime] = mapped_column(DateTime)
    updated_at: Mapped[datetime] = mapped_column(DateTime)


class SourceRun(Base):
    """Journal : un passage du robot sur une source."""

    __tablename__ = "source_runs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(String(100), index=True)
    run_at: Mapped[datetime] = mapped_column(DateTime, index=True)
    status: Mapped[str] = mapped_column(String(20))  # ok | empty | error
    found: Mapped[int] = mapped_column(Integer, default=0)
    new_count: Mapped[int] = mapped_column(Integer, default=0)
    updated_count: Mapped[int] = mapped_column(Integer, default=0)
    ignored_expired: Mapped[int] = mapped_column(Integer, default=0)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)


class Document(Base):
    """Un PDF déjà reçu. Le hash SHA-256 évite de retraiter le même fichier."""

    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    nom: Mapped[str] = mapped_column(String(255))
    hash: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    nb_pages: Mapped[int] = mapped_column(Integer)
    ajoute_le: Mapped[datetime] = mapped_column(DateTime)
    chunks: Mapped[list[DocumentChunk]] = relationship(
        back_populates="document",
        cascade="all, delete-orphan",
        passive_deletes=True,
    )


class DocumentChunk(Base):
    """Morceau de texte d'un PDF, conservé pour reconstruire ChromaDB depuis MySQL."""

    __tablename__ = "document_chunks"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    document_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    page_number: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    document: Mapped[Document] = relationship(back_populates="chunks")


class Conversation(Base):
    """Un échange question / réponse, rattaché à une session de chat."""

    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), index=True)
    question: Mapped[str] = mapped_column(Text)
    reponse: Mapped[str] = mapped_column(Text)
    sources: Mapped[list | dict | None] = mapped_column(JSON, nullable=True)
    cree_le: Mapped[datetime] = mapped_column(DateTime)


engine = None
SessionLocal = None


@event.listens_for(Engine, "connect")
def _activer_cles_etrangeres_sqlite(dbapi_connection, _connection_record) -> None:
    """SQLite ignore les clés étrangères tant que ce PRAGMA n'est pas activé."""
    module = type(dbapi_connection).__module__
    if module.startswith("sqlite3") or module.startswith("pysqlite"):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON")
        cursor.close()


def init_db(url: str | None = None) -> None:
    """Crée le moteur et les tables si elles n'existent pas."""
    global engine, SessionLocal
    url = url or settings.database_url
    kwargs: dict = {"pool_pre_ping": True}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    engine = create_engine(url, **kwargs)
    SessionLocal = sessionmaker(bind=engine, expire_on_commit=False)
    Base.metadata.create_all(engine)


@contextmanager
def session_scope():
    if SessionLocal is None:
        init_db()
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def opp_to_dict(o: Opportunity) -> dict:
    return {
        "id": o.id,
        "source": o.source,
        "title": o.title,
        "category": o.category,
        "description": o.description,
        "url": o.url,
        "location": o.location,
        "start_date": o.start_date.isoformat() if o.start_date else None,
        "end_date": o.end_date.isoformat() if o.end_date else None,
        "deadline": o.deadline.isoformat() if o.deadline else None,
        "status": o.status,
        "first_seen_at": o.first_seen_at.isoformat() if o.first_seen_at else None,
        "updated_at": o.updated_at.isoformat() if o.updated_at else None,
    }


def trouver_document_par_hash(session, hash_sha256: str) -> Document | None:
    """Retourne le document déjà enregistré pour ce hash, ou None."""
    return session.scalar(select(Document).where(Document.hash == hash_sha256))


def lister_documents(session) -> list[Document]:
    """Tous les PDF enregistrés, du plus ancien au plus récent."""
    return list(session.scalars(select(Document).order_by(Document.id)))


def compter_chunks(session, document_id: int) -> int:
    """Nombre de morceaux encore stockés pour un document."""
    return len(session.scalars(select(DocumentChunk).where(DocumentChunk.document_id == document_id)).all())


def creer_document(
    session,
    *,
    nom: str,
    hash_sha256: str,
    nb_pages: int,
    chunks: list[dict] | None = None,
) -> Document:
    """Enregistre un document et ses morceaux. Refuse un hash déjà connu."""
    if trouver_document_par_hash(session, hash_sha256):
        raise ValueError("Un document avec cette empreinte existe déjà")
    maintenant = utcnow()
    document = Document(nom=nom, hash=hash_sha256, nb_pages=nb_pages, ajoute_le=maintenant)
    session.add(document)
    session.flush()
    for chunk in chunks or []:
        session.add(
            DocumentChunk(
                document_id=document.id,
                chunk_index=int(chunk["chunk_index"]),
                page_number=int(chunk["page_number"]),
                content=str(chunk["content"]),
                created_at=maintenant,
            )
        )
    session.flush()
    return document


def supprimer_document(session, document_id: int) -> bool:
    """Supprime un document et ses chunks (cascade). Retourne False s'il n'existe pas."""
    document = session.get(Document, document_id)
    if document is None:
        return False
    session.delete(document)
    session.flush()
    return True


def enregistrer_echange(
    session,
    session_id: str,
    question: str,
    reponse: str,
    sources: list | dict | None = None,
) -> Conversation:
    """Enregistre un échange de chat pour une session."""
    echange = Conversation(
        session_id=session_id,
        question=question,
        reponse=reponse,
        sources=sources if sources is not None else [],
        cree_le=utcnow(),
    )
    session.add(echange)
    session.flush()
    return echange


def lister_chunks_pour_index(session) -> list[dict]:
    """Tous les morceaux, avec le nom et la date du document, pour reconstruire ChromaDB."""
    lignes = session.execute(
        select(DocumentChunk, Document)
        .join(Document, DocumentChunk.document_id == Document.id)
        .order_by(Document.id, DocumentChunk.chunk_index)
    )
    resultat = []
    for chunk, document in lignes:
        resultat.append(
            {
                "document_id": document.id,
                "nom": document.nom,
                "ajoute_le": document.ajoute_le.isoformat(),
                "chunk_index": chunk.chunk_index,
                "page_number": chunk.page_number,
                "content": chunk.content,
            }
        )
    return resultat


def derniers_echanges(session, session_id: str, limite: int = 5) -> list[Conversation]:
    """Les `limite` derniers échanges d'une session, du plus ancien au plus récent."""
    recents = list(
        session.scalars(
            select(Conversation)
            .where(Conversation.session_id == session_id)
            .order_by(Conversation.cree_le.desc(), Conversation.id.desc())
            .limit(limite)
        )
    )
    recents.reverse()
    return recents
