"""API FastAPI : veille, chat RAG, voix, administration et documentation Swagger."""
from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from apscheduler.schedulers.background import BackgroundScheduler
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import or_, select

from .config import load_sources, settings
from .db import (
    Document,
    Opportunity,
    SourceRun,
    compter_chunks,
    init_db,
    lister_documents,
    opp_to_dict,
    session_scope,
)
from .documents.pdf_loader import PdfInvalide, PdfTropVolumineux
from .documents.service import ingerer_pdf, reindexer_documents, supprimer_document_complet
from .logging_setup import setup_logging
from .pipeline import guarded_run, is_running
from .rag.generator import GenerationIndisponible
from .rag.retriever import RechercheIndisponible
from .rag.service import repondre
from .security import exiger_admin, exiger_scrape, verifier_debit
from .vectorstore import reindexer_opportunites
from .voice.service import TranscriptionVide, repondre_vocal
from .voice.stt import AudioInvalide, TranscriptionIndisponible
from .voice.tts import SyntheseIndisponible

setup_logging()
log = logging.getLogger("dic.api")

TAGS = [
    {"name": "Chat", "description": "Questions écrites ou vocales, avec réponses sourcées (RAG)."},
    {"name": "Veille & Opportunités", "description": "Collecte des annonces et consultation des opportunités."},
    {"name": "Administration", "description": "Gestion des PDF et reconstruction de ChromaDB. Jeton X-Admin-Token requis."},
    {"name": "Santé", "description": "Vérification simple que le service répond."},
]

DESCRIPTION = """
Backend de **DIC AI**, l'assistant du Digital Innovation Club (DIC) de l'INSTI-Lokossa (Bénin).

- **Chat RAG** : `POST /chat` et `POST /chat/voice` répondent à partir des PDF du club et des opportunités ouvertes.
- **Veille** : collecte périodique des hackathons, concours, CTF et formations.
- **Administration** : dépôt, liste, suppression des PDF et réindexation ChromaDB (`X-Admin-Token`).
- **Sécurité** : jetons `X-Admin-Token` et `X-Scrape-Token`, CORS limité au site du club, limitation de débit par session.
"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Démarre la base et le planificateur, puis les arrête proprement."""
    log.info("Démarrage de DIC AI")
    init_db()
    log.info("Tables SQLAlchemy prêtes")
    scheduler = None
    if settings.scheduler_enabled:
        scheduler = BackgroundScheduler(timezone="UTC")
        scheduler.add_job(
            guarded_run, "interval", minutes=settings.scheduler_tick_minutes,
            id="veille", max_instances=1, coalesce=True,
        )
        scheduler.start()
        log.info("Planificateur démarré : vérification toutes les %d min", settings.scheduler_tick_minutes)
    else:
        log.info("Planificateur désactivé (SCHEDULER_ENABLED=false)")
    yield
    if scheduler:
        scheduler.shutdown(wait=False)
        log.info("Planificateur arrêté")
    log.info("Arrêt de DIC AI")


app = FastAPI(
    title="DIC AI — API Backend",
    description=DESCRIPTION,
    version="0.6.0",
    openapi_tags=TAGS,
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-Admin-Token", "X-Scrape-Token"],
)


class ChatRequest(BaseModel):
    """Question d'un étudiant, rattachée à une session de conversation."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [{"question": "Quels hackathons sont encore ouverts ?", "session_id": "session-etudiante-1"}]
        }
    )
    question: str = Field(..., min_length=1, max_length=2000, description="Question de l'étudiant.")
    session_id: str = Field(..., min_length=1, max_length=64, description="Identifiant de session.")

    @field_validator("question", "session_id")
    @classmethod
    def _non_vide(cls, valeur: str) -> str:
        texte = (valeur or "").strip()
        if not texte:
            raise ValueError("Ce champ ne peut pas être vide")
        return texte


class SourceReponse(BaseModel):
    titre: str = Field(..., description="Nom du document ou titre de l'opportunité.")
    url: str = Field(..., description="Lien officiel s'il existe, sinon chaîne vide.")
    type: str = Field(..., description='Type de source : "document" ou "opportunité".')


class ChatResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "answer": "Le hackathon IA se termine le 10 janvier 2027.",
                    "sources": [{"titre": "Hackathon IA", "url": "https://exemple.org/hackathon", "type": "opportunité"}],
                }
            ]
        }
    )
    answer: str = Field(..., description="Réponse courte en français, fondée uniquement sur les extraits.")
    sources: list[SourceReponse] = Field(default_factory=list, description="Sources dédupliquées.")


class ChatVoiceResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "transcript": "Quels hackathons sont encore ouverts ?",
                    "answer": "Le hackathon IA se termine le 10 janvier 2027.",
                    "sources": [{"titre": "Hackathon IA", "url": "https://exemple.org/hackathon", "type": "opportunité"}],
                    "audio_base64": "SUQzBAAAAAA=",
                    "audio_mime_type": "audio/mpeg",
                }
            ]
        }
    )
    transcript: str = Field(..., description="Texte transcrit par Whisper, en français.")
    answer: str = Field(..., description="Réponse courte en français.")
    sources: list[SourceReponse] = Field(default_factory=list)
    audio_base64: str = Field(..., description="Audio MP3 de la réponse, encodé en base64.")
    audio_mime_type: str = Field(default="audio/mpeg", description="Type MIME de l'audio renvoyé.")


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["ok"])
    scraping_en_cours: bool = Field(..., description="Vrai si un passage de veille est en cours.")


class ScrapeResponse(BaseModel):
    status: str = Field(..., examples=["started"])
    force: bool | None = None
    source: str | None = None


class OpportunityResponse(BaseModel):
    id: int
    source: str
    title: str
    category: str
    description: str | None = None
    url: str | None = None
    location: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    deadline: str | None = None
    status: str
    first_seen_at: str | None = None
    updated_at: str | None = None


class SourceStatusResponse(BaseModel):
    source: str
    type: str
    enabled: bool
    last_run: str | None = None
    status: str
    found: int | None = None
    new: int | None = None
    error: str | None = None


class DocumentAdminResponse(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "id": 1,
                    "nom": "reglement.pdf",
                    "hash": "a" * 64,
                    "nb_pages": 2,
                    "nb_chunks": 3,
                    "deja_existant": False,
                }
            ]
        }
    )
    id: int
    nom: str
    hash: str
    nb_pages: int
    nb_chunks: int
    deja_existant: bool = Field(..., description="Vrai si ce PDF (même SHA-256) était déjà enregistré.")


class DocumentListItem(BaseModel):
    id: int
    nom: str
    hash: str
    nb_pages: int
    ajoute_le: str | None = None


class DeleteDocumentResponse(BaseModel):
    status: str = Field(..., examples=["deleted"])
    id: int


class ReindexResponse(BaseModel):
    documents: int = Field(..., description="Nombre de morceaux PDF réindexés dans dic_documents.")
    opportunites: int = Field(..., description="Nombre d'opportunités ouvertes réindexées.")


def _document_sortie(resultat: dict) -> dict:
    document_id = resultat["document_id"]
    nb_chunks = resultat.get("nb_chunks") or 0
    if resultat["status"] == "duplicate":
        with session_scope() as session:
            nb_chunks = compter_chunks(session, document_id)
    return {
        "id": document_id,
        "nom": resultat["nom"],
        "hash": resultat["hash"],
        "nb_pages": resultat["nb_pages"],
        "nb_chunks": nb_chunks,
        "deja_existant": resultat["status"] == "duplicate",
    }


@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["Santé"],
    summary="Vérifier que l'API répond",
    description="Health check Render : réponse rapide, sans appel externe ni lecture lourde.",
)
def health():
    return {"status": "ok", "scraping_en_cours": is_running()}


@app.post(
    "/chat",
    response_model=ChatResponse,
    tags=["Chat"],
    summary="Poser une question à DIC AI",
    description=(
        "Recherche des extraits dans les PDF du club et les opportunités ouvertes, "
        "puis demande à Gemini une réponse courte en français. "
        "L'échange est enregistré dans l'historique de la session. "
        "Le débit est limité par session_id."
    ),
    responses={
        400: {"description": "Question ou session_id vide."},
        429: {"description": "Trop de requêtes pour cette session."},
        503: {"description": "Gemini ou ChromaDB est temporairement indisponible."},
    },
)
async def chat(payload: ChatRequest):
    verifier_debit(payload.session_id, "chat", settings.chat_rate_limit)
    try:
        return await repondre(payload.question, payload.session_id)
    except (GenerationIndisponible, RechercheIndisponible) as exc:
        log.warning("Chat indisponible : %s", exc)
        raise HTTPException(503, str(exc)) from exc


@app.post(
    "/chat/voice",
    response_model=ChatVoiceResponse,
    tags=["Chat"],
    summary="Poser une question à voix haute",
    description=(
        "Reçoit un fichier audio (wav, mp3 ou webm, 10 Mo max), le transcrit avec Whisper "
        "en français, passe par le même pipeline RAG que POST /chat, puis renvoie la réponse "
        "et sa synthèse vocale MP3 encodée en base64."
    ),
    responses={
        400: {"description": "Audio invalide, session vide ou transcription vide."},
        413: {"description": "Fichier audio trop volumineux."},
        429: {"description": "Trop de requêtes pour cette session."},
        503: {"description": "Whisper, Gemini, ChromaDB ou edge-tts est temporairement indisponible."},
    },
)
async def chat_voice(
    audio: UploadFile = File(..., description="Fichier audio wav, mp3 ou webm."),
    session_id: str = Form(..., min_length=1, max_length=64, description="Identifiant de session."),
):
    session = (session_id or "").strip()
    if not session:
        raise HTTPException(400, "session_id ne peut pas être vide")
    verifier_debit(session, "chat_voice", settings.chat_voice_rate_limit)
    contenu = await audio.read()
    if len(contenu) > settings.max_audio_bytes:
        raise HTTPException(413, "Fichier audio trop volumineux")
    try:
        return await repondre_vocal(contenu, audio.filename or "", session)
    except AudioInvalide as exc:
        raise HTTPException(400, str(exc)) from exc
    except TranscriptionVide as exc:
        raise HTTPException(400, str(exc)) from exc
    except (TranscriptionIndisponible, SyntheseIndisponible, GenerationIndisponible, RechercheIndisponible) as exc:
        log.warning("Chat vocal indisponible : %s", exc)
        raise HTTPException(503, str(exc)) from exc


@app.post(
    "/scrape/run",
    status_code=202,
    response_model=ScrapeResponse,
    tags=["Veille & Opportunités"],
    summary="Lancer un passage de veille",
    description="Réveille le service et lance la veille en arrière-plan. Exige l'en-tête X-Scrape-Token.",
    dependencies=[Depends(exiger_scrape)],
    responses={
        401: {"description": "Jeton de veille manquant."},
        403: {"description": "Jeton de veille invalide."},
        404: {"description": "Source inconnue."},
        503: {"description": "SCRAPE_TOKEN n'est pas configuré."},
    },
)
def trigger(background: BackgroundTasks, force: bool = False, source: str | None = None):
    if source and source.lower() not in {s.name.lower() for s in load_sources()}:
        raise HTTPException(404, f"Source inconnue : {source}")
    if is_running():
        return {"status": "already_running"}
    background.add_task(guarded_run, force, source)
    return {"status": "started", "force": force, "source": source}


@app.get(
    "/opportunities",
    response_model=list[OpportunityResponse],
    tags=["Veille & Opportunités"],
    summary="Lister les opportunités",
    description="Annonces collectées par la veille. Filtres : status, category, source, q, limit.",
)
def list_opportunities(
    status: str = "open",
    category: str | None = None,
    source: str | None = None,
    q: str | None = None,
    limit: int = 50,
):
    limit = max(1, min(limit, 200))
    query = select(Opportunity)
    if status != "all":
        query = query.where(Opportunity.status == status)
    if category:
        query = query.where(Opportunity.category == category)
    if source:
        query = query.where(Opportunity.source == source)
    if q:
        like = f"%{q}%"
        query = query.where(or_(Opportunity.title.like(like), Opportunity.description.like(like)))
    query = query.order_by(Opportunity.deadline.is_(None), Opportunity.deadline, Opportunity.id.desc()).limit(limit)
    with session_scope() as session:
        return [opp_to_dict(o) for o in session.scalars(query)]


@app.get(
    "/sources/status",
    response_model=list[SourceStatusResponse],
    tags=["Veille & Opportunités"],
    summary="État du dernier passage de chaque source",
    description="Permet de distinguer une source vide d'une source en erreur.",
)
def sources_status():
    out = []
    with session_scope() as session:
        for s in load_sources():
            last = session.scalar(
                select(SourceRun).where(SourceRun.source == s.name).order_by(SourceRun.run_at.desc()).limit(1)
            )
            out.append(
                {
                    "source": s.name,
                    "type": s.type,
                    "enabled": s.enabled,
                    "last_run": last.run_at.isoformat() if last else None,
                    "status": last.status if last else "jamais",
                    "found": last.found if last else None,
                    "new": last.new_count if last else None,
                    "error": last.error if last else None,
                }
            )
    return out


@app.post(
    "/admin/documents",
    response_model=DocumentAdminResponse,
    tags=["Administration"],
    summary="Déposer un PDF",
    description="Valide le PDF (10 Mo max), l'ingère sans bloquer le serveur, et refuse un doublon SHA-256.",
    dependencies=[Depends(exiger_admin)],
    responses={
        400: {"description": "Fichier PDF invalide."},
        401: {"description": "Jeton admin manquant."},
        403: {"description": "Jeton admin invalide."},
        413: {"description": "PDF trop volumineux."},
        503: {"description": "ADMIN_TOKEN absent ou indexation indisponible."},
    },
)
async def admin_upload_document(fichier: UploadFile = File(..., description="Fichier PDF à indexer.")):
    contenu = await fichier.read()
    if len(contenu) > settings.max_pdf_bytes:
        raise HTTPException(413, "Fichier trop volumineux")
    try:
        resultat = await asyncio.to_thread(ingerer_pdf, contenu, fichier.filename or "document.pdf")
    except PdfTropVolumineux as exc:
        raise HTTPException(413, str(exc)) from exc
    except PdfInvalide as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:
        log.exception("Ingestion PDF impossible")
        raise HTTPException(503, "L'indexation du document est temporairement indisponible.") from exc
    return _document_sortie(resultat)


@app.get(
    "/admin/documents",
    response_model=list[DocumentListItem],
    tags=["Administration"],
    summary="Lister les PDF enregistrés",
    description="Retourne les documents présents dans MySQL.",
    dependencies=[Depends(exiger_admin)],
    responses={
        401: {"description": "Jeton admin manquant."},
        403: {"description": "Jeton admin invalide."},
        503: {"description": "ADMIN_TOKEN n'est pas configuré."},
    },
)
def admin_list_documents():
    with session_scope() as session:
        return [
            {
                "id": doc.id,
                "nom": doc.nom,
                "hash": doc.hash,
                "nb_pages": doc.nb_pages,
                "ajoute_le": doc.ajoute_le.isoformat() if doc.ajoute_le else None,
            }
            for doc in lister_documents(session)
        ]


@app.delete(
    "/admin/documents/{document_id}",
    response_model=DeleteDocumentResponse,
    tags=["Administration"],
    summary="Supprimer un PDF",
    description="Supprime le document de MySQL (chunks en cascade) et de ChromaDB dic_documents.",
    dependencies=[Depends(exiger_admin)],
    responses={
        401: {"description": "Jeton admin manquant."},
        403: {"description": "Jeton admin invalide."},
        404: {"description": "Document introuvable."},
        503: {"description": "ADMIN_TOKEN absent ou suppression vectorielle indisponible."},
    },
)
async def admin_delete_document(document_id: int):
    try:
        supprime = await asyncio.to_thread(supprimer_document_complet, document_id)
    except Exception as exc:
        log.exception("Suppression du document %s impossible", document_id)
        raise HTTPException(503, "La suppression du document est temporairement indisponible.") from exc
    if not supprime:
        raise HTTPException(404, "Document introuvable")
    return {"status": "deleted", "id": document_id}


@app.post(
    "/admin/reindex",
    response_model=ReindexResponse,
    tags=["Administration"],
    summary="Reconstruire ChromaDB depuis MySQL",
    description=(
        "Reconstruit dic_documents depuis document_chunks et dic_opportunities "
        "depuis les opportunités ouvertes. Utile après un redémarrage Render."
    ),
    dependencies=[Depends(exiger_admin)],
    responses={
        401: {"description": "Jeton admin manquant."},
        403: {"description": "Jeton admin invalide."},
        503: {"description": "ADMIN_TOKEN absent ou ChromaDB indisponible."},
    },
)
async def admin_reindex():
    try:
        nb_docs = await asyncio.to_thread(reindexer_documents)
        nb_opps = await asyncio.to_thread(reindexer_opportunites)
    except Exception as exc:
        log.exception("Réindexation impossible")
        raise HTTPException(503, "La réindexation est temporairement indisponible.") from exc
    return {"documents": nb_docs, "opportunites": nb_opps}
