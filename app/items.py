"""Format commun d'une annonce, normalisation et calcul du statut."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from urllib.parse import urljoin

from .utils import clean_url, normalize_text, to_date

ALLOWED_CATEGORIES = {"hackathon", "concours", "formation", "conference", "ctf", "autre"}
_ALIASES = {
    "competition": "concours",
    "challenge": "concours",
    "contest": "concours",
    "workshop": "formation",
    "atelier": "formation",
    "training": "formation",
    "meetup": "conference",
    "summit": "conference",
    "conferences": "conference",
}


@dataclass
class Item:
    title: str
    category: str = "autre"
    description: str | None = None
    url: str | None = None
    location: str | None = None
    start_date: date | None = None
    end_date: date | None = None
    deadline: date | None = None

    def fingerprint(self, source: str) -> str:
        """Identifiant stable : même source + même lien + même titre = même annonce."""
        key = "|".join(
            [normalize_text(source), (self.url or "").rstrip("/").lower(), normalize_text(self.title)]
        )
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def content_hash(self) -> str:
        """Empreinte des champs qui comptent (dates, lieu). La description est exclue :
        Gemini la reformule à chaque passage, ce qui créerait de fausses mises à jour."""
        payload = "|".join(str(x) for x in (self.start_date, self.end_date, self.deadline, self.location or ""))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def normalize_category(value, hint: str = "autre") -> str:
    v = normalize_text(str(value or ""))
    v = _ALIASES.get(v, v)
    if v in ALLOWED_CATEGORIES:
        return v
    return hint if hint in ALLOWED_CATEGORIES else "autre"


def _clip(value, limit: int) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text[:limit] if text else None


def normalize_item(raw: dict, hint: str, fallback_url: str) -> Item | None:
    """Transforme un dictionnaire brut (Gemini, RSS, API) en Item propre, ou None."""
    title = _clip(raw.get("title"), 490)
    if not title or len(title) < 3:
        return None
    url = clean_url(urljoin(fallback_url, str(raw["url"]))) if raw.get("url") else None
    return Item(
        title=title,
        category=normalize_category(raw.get("category"), hint),
        description=_clip(raw.get("description"), 1500),
        url=url or clean_url(fallback_url),
        location=_clip(raw.get("location"), 250),
        start_date=to_date(raw.get("start_date")),
        end_date=to_date(raw.get("end_date")),
        deadline=to_date(raw.get("deadline")),
    )


def compute_status(start_date, end_date, deadline, today: date) -> str:
    """'expired' si la date de référence est passée, sinon 'open'.
    Référence : date limite d'inscription, sinon fin de l'événement, sinon début."""
    reference = deadline or end_date or start_date
    return "expired" if reference and reference < today else "open"
