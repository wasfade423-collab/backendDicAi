"""Lecture d'un PDF : contrôle de taille et de format, hash SHA-256, texte page par page."""
from __future__ import annotations

import hashlib
import logging
import re

import pymupdf as fitz

from ..config import settings

log = logging.getLogger("dic.documents")

_ESPACES = re.compile(r"[ \t]+")
_LIGNES_VIDES = re.compile(r"\n{3,}")


class PdfInvalide(ValueError):
    """Le fichier n'est pas un PDF lisible."""


class PdfTropVolumineux(ValueError):
    """Le fichier dépasse la taille maximale autorisée."""


def sha256_fichier(contenu: bytes) -> str:
    """Empreinte SHA-256 du fichier, utilisée pour détecter un PDF déjà envoyé."""
    return hashlib.sha256(contenu).hexdigest()


def verifier_taille(contenu: bytes, max_bytes: int | None = None) -> None:
    limite = settings.max_pdf_bytes if max_bytes is None else max_bytes
    if len(contenu) > limite:
        raise PdfTropVolumineux(
            f"Fichier trop volumineux ({len(contenu)} octets, maximum {limite} octets)"
        )


def verifier_format_pdf(contenu: bytes) -> None:
    """Un PDF commence par '%PDF' (éventuellement précédé d'espaces)."""
    debut = contenu.lstrip()[:5]
    if not debut.startswith(b"%PDF"):
        raise PdfInvalide("Le fichier n'est pas un PDF valide")


def nettoyer_texte(texte: str) -> str:
    """Retire les espaces inutiles tout en gardant les paragraphes."""
    if not texte:
        return ""
    texte = texte.replace("\r\n", "\n").replace("\r", "\n").replace("\xa0", " ")
    lignes = [_ESPACES.sub(" ", ligne).strip() for ligne in texte.split("\n")]
    return _LIGNES_VIDES.sub("\n\n", "\n".join(lignes)).strip()


def extraire_pdf(contenu: bytes, max_bytes: int | None = None) -> dict:
    """Valide le PDF puis retourne le texte nettoyé de chaque page.

    Retour : {"nb_pages": int, "pages": [{"page_number": 1, "texte": "..."}, ...]}
    """
    verifier_taille(contenu, max_bytes)
    verifier_format_pdf(contenu)
    try:
        document = fitz.open(stream=contenu, filetype="pdf")
    except Exception as exc:
        raise PdfInvalide(f"PDF illisible : {exc}") from exc

    try:
        if document.is_encrypted:
            raise PdfInvalide("Les PDF protégés par mot de passe ne sont pas acceptés")
        pages = []
        for index, page in enumerate(document, start=1):
            pages.append({"page_number": index, "texte": nettoyer_texte(page.get_text("text"))})
        nb_pages = document.page_count
    finally:
        document.close()

    log.info("PDF lu : %d page(s)", nb_pages)
    return {"nb_pages": nb_pages, "pages": pages}
