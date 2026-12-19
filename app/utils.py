"""Petites fonctions utilitaires : dates, URL, texte."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from dateutil import parser as dateparser

_TRACKING_KEYS = {"fbclid", "gclid", "mc_cid", "mc_eid", "igshid"}


def utcnow() -> datetime:
    """Date et heure UTC, sans fuseau (pratique pour MySQL/SQLite)."""
    return datetime.now(timezone.utc).replace(tzinfo=None)


def today_utc() -> date:
    return datetime.now(timezone.utc).date()


def clean_url(url: str | None) -> str | None:
    """Retire les paramètres de suivi (utm_*, fbclid...) et le fragment (#...)."""
    if not url or not isinstance(url, str):
        return None
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https") or not parts.netloc:
        return None
    query = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not k.lower().startswith("utm_") and k.lower() not in _TRACKING_KEYS
    ]
    return urlunsplit((parts.scheme, parts.netloc.lower(), parts.path, urlencode(query), ""))


def normalize_text(value: str | None) -> str:
    """Minuscules, sans accents, sans ponctuation : sert à comparer des titres."""
    if not value:
        return ""
    value = unicodedata.normalize("NFKD", value)
    value = "".join(c for c in value if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


def to_date(value) -> date | None:
    """Convertit une valeur (str, date, datetime) en date, ou None si impossible."""
    if value in (None, ""):
        return None
    if isinstance(value, datetime):
        result = value.date()
    elif isinstance(value, date):
        result = value
    else:
        try:
            result = dateparser.parse(str(value)).date()
        except (ValueError, OverflowError, TypeError):
            return None
    return result if 2000 <= result.year <= 2100 else None
