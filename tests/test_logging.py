"""Tests de la journalisation en français."""
import logging

from app.logging_setup import FormateurFrancais, setup_logging


def test_setup_logging_est_idempotent():
    setup_logging("INFO")
    setup_logging("INFO")
    racine = logging.getLogger()
    assert racine.handlers
    assert getattr(racine, "_dic_configure", False) is True


def test_formateur_affiche_les_niveaux_en_francais():
    formateur = FormateurFrancais("%(levelname)s %(message)s")
    record = logging.LogRecord("dic", logging.WARNING, __file__, 1, "disque presque plein", (), None)
    assert formateur.format(record) == "ATTENTION disque presque plein"
    record_err = logging.LogRecord("dic", logging.ERROR, __file__, 1, "base injoignable", (), None)
    assert formateur.format(record_err) == "ERREUR base injoignable"
