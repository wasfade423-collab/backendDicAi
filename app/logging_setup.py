"""Journalisation lisible en français pour DIC AI."""
from __future__ import annotations

import logging

from .config import settings

# Libellés affichés à la place des noms anglais de la bibliothèque standard.
NIVEAUX_FR = {
    logging.DEBUG: "DÉBOGAGE",
    logging.INFO: "INFO",
    logging.WARNING: "ATTENTION",
    logging.ERROR: "ERREUR",
    logging.CRITICAL: "CRITIQUE",
}

FORMAT = "%(asctime)s | %(levelname)-9s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


class FormateurFrancais(logging.Formatter):
    """Affiche le niveau en français (ATTENTION, ERREUR...)."""

    def format(self, record: logging.LogRecord) -> str:
        record.levelname = NIVEAUX_FR.get(record.levelno, record.levelname)
        return super().format(record)


def setup_logging(level: str | None = None) -> None:
    """Configure la journalisation une seule fois, avec un format lisible."""
    niveau = (level or settings.log_level or "INFO").upper()
    racine = logging.getLogger()
    if getattr(racine, "_dic_configure", False):
        racine.setLevel(niveau)
        return

    handler = logging.StreamHandler()
    handler.setFormatter(FormateurFrancais(FORMAT, DATE_FORMAT))
    racine.handlers.clear()
    racine.addHandler(handler)
    racine.setLevel(niveau)
    racine._dic_configure = True  # type: ignore[attr-defined]
    logging.getLogger("dic").info("Journalisation prête (niveau %s)", niveau)
