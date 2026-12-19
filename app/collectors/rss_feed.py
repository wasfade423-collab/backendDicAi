"""Collecteur pour les flux RSS (CTFtime). Les annonces sont déjà structurées."""
from __future__ import annotations

import logging

import feedparser
from bs4 import BeautifulSoup

from ..config import SourceConfig
from .base import CollectContext, CollectedPage

log = logging.getLogger("dic.collector.rss")


def _plain(html: str | None) -> str:
    if not html:
        return ""
    return BeautifulSoup(html, "lxml").get_text(" ", strip=True)


def collect(source: SourceConfig, ctx: CollectContext) -> list[CollectedPage]:
    pages: list[CollectedPage] = []
    errors: list[Exception] = []
    for url in source.urls:
        try:
            resp = ctx.get(url)
            feed = feedparser.parse(resp.content)
            items = []
            for entry in feed.entries:
                # CTFtime ajoute start_date / finish_date (ex. 20261219T090000) et url (site officiel)
                items.append(
                    {
                        "title": entry.get("title"),
                        "url": entry.get("url") or entry.get("link"),
                        "description": _plain(entry.get("summary") or entry.get("description")),
                        "start_date": entry.get("start_date"),
                        "end_date": entry.get("finish_date"),
                        "deadline": None,
                        "location": entry.get("location"),
                        "category": source.category_hint,
                    }
                )
            if not items:
                log.info("%s : flux lu mais vide", url)
            pages.append(CollectedPage(url=url, items=items))
        except Exception as exc:
            log.warning("%s : échec (%s)", url, exc)
            errors.append(exc)
    if not pages and errors:
        raise errors[-1]
    return pages
