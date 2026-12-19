"""Sécurité : jetons d'API et limitation de débit en mémoire."""
from __future__ import annotations

import logging
import secrets
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Security
from fastapi.security import APIKeyHeader

from .config import settings

log = logging.getLogger("dic.security")

admin_token_header = APIKeyHeader(
    name="X-Admin-Token",
    scheme_name="AdminToken",
    auto_error=False,
    description="Jeton d'administration (variable ADMIN_TOKEN).",
)
scrape_token_header = APIKeyHeader(
    name="X-Scrape-Token",
    scheme_name="ScrapeToken",
    auto_error=False,
    description="Jeton de déclenchement de la veille (variable SCRAPE_TOKEN).",
)

# Horodatages des requêtes récentes, par (route, session_id).
_compteurs: dict[tuple[str, str], deque[float]] = defaultdict(deque)


def jetons_identiques(fourni: str, attendu: str) -> bool:
    """Compare deux jetons en temps constant. N'utilise jamais == ."""
    gauche = (fourni or "").encode("utf-8")
    droite = (attendu or "").encode("utf-8")
    if len(gauche) != len(droite):
        secrets.compare_digest(droite, droite)
        return False
    return secrets.compare_digest(gauche, droite)


def _exiger_jeton(fourni: str | None, attendu: str, nom_variable: str) -> None:
    if not attendu:
        raise HTTPException(503, f"{nom_variable} n'est pas configuré sur le serveur")
    if not fourni:
        raise HTTPException(401, "Jeton manquant")
    if not jetons_identiques(fourni, attendu):
        raise HTTPException(403, "Jeton invalide")


def exiger_admin(x_admin_token: str | None = Security(admin_token_header)) -> None:
    """Protège les routes /admin/*."""
    _exiger_jeton(x_admin_token, settings.admin_token, "ADMIN_TOKEN")


def exiger_scrape(x_scrape_token: str | None = Security(scrape_token_header)) -> None:
    """Protège POST /scrape/run."""
    _exiger_jeton(x_scrape_token, settings.scrape_token, "SCRAPE_TOKEN")


def _seuil(valeur: str) -> int:
    """Lit un seuil du type '30/minute'."""
    try:
        return max(1, int(str(valeur).split("/")[0]))
    except (TypeError, ValueError):
        return 30


def reset_limiteur() -> None:
    """Vide les compteurs (utile entre deux tests)."""
    _compteurs.clear()


def verifier_debit(session_id: str, route: str, seuil: str) -> None:
    """Refuse la requête (HTTP 429) si la session a dépassé le seuil par minute."""
    maintenant = time.monotonic()
    cle = (route, session_id)
    fenetre = _compteurs[cle]
    while fenetre and maintenant - fenetre[0] >= 60:
        fenetre.popleft()
    limite = _seuil(seuil)
    if len(fenetre) >= limite:
        retry = max(1, int(60 - (maintenant - fenetre[0])) + 1)
        log.warning("Débit dépassé pour la session %s sur %s", session_id, route)
        raise HTTPException(
            status_code=429,
            detail="Trop de requêtes pour cette session. Réessayez dans quelques instants.",
            headers={"Retry-After": str(retry)},
        )
    fenetre.append(maintenant)
