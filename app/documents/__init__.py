"""Module documents : lecture des PDF, découpage et ingestion vers MySQL + ChromaDB."""

from .chunker import decouper_pages
from .pdf_loader import PdfInvalide, PdfTropVolumineux, extraire_pdf, sha256_fichier
from .service import ingerer_pdf, reindexer_documents, supprimer_document_complet

__all__ = [
    "PdfInvalide",
    "PdfTropVolumineux",
    "decouper_pages",
    "extraire_pdf",
    "ingerer_pdf",
    "reindexer_documents",
    "sha256_fichier",
    "supprimer_document_complet",
]
