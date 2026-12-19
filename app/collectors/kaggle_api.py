"""Collecteur Kaggle via l'API officielle (clé requise : KAGGLE_USERNAME et KAGGLE_KEY).

NB : le format de réponse de l'API n'a pas pu être testé en direct ; les champs sont lus de
façon tolérante. Si Kaggle a changé son API, ajuste les noms de champs ci-dessous."""
from __future__ import annotations

import logging

from ..config import SourceConfig, settings
from ..utils import to_date, today_utc
from .base import CollectContext, CollectedPage

log = logging.getLogger("dic.collector.kaggle")

API_URL = "https://www.kaggle.com/api/v1/competitions/list"


def collect(source: SourceConfig, ctx: CollectContext) -> list[CollectedPage]:
    if not (settings.kaggle_username and settings.kaggle_key):
        raise RuntimeError("KAGGLE_USERNAME et KAGGLE_KEY manquants (voir .env.example)")

    ctx.wait(API_URL)
    resp = ctx.client.get(
        API_URL,
        params={"sortBy": "latestDeadline", "category": "all", "group": "general"},
        auth=(settings.kaggle_username, settings.kaggle_key),
    )
    resp.raise_for_status()
    today = today_utc()

    items = []
    for c in resp.json():
        deadline = to_date(c.get("deadline"))
        if deadline and deadline < today:
            continue
        ref = c.get("url") or c.get("ref") or ""
        url = ref if str(ref).startswith("http") else f"https://www.kaggle.com/competitions/{ref}"
        description = (c.get("description") or "").strip()
        reward = c.get("reward")
        if reward:
            description = f"{description} Récompense : {reward}.".strip()
        items.append(
            {
                "title": c.get("title"),
                "url": url,
                "description": description,
                "deadline": deadline,
                "end_date": deadline,
                "category": source.category_hint,
                "location": "En ligne",
            }
        )
    return [CollectedPage(url=source.urls[0], items=items)]
