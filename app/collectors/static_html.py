"""Collecteur pour les pages HTML classiques (httpx + BeautifulSoup)."""
from __future__ import annotations

import logging

from ..config import SourceConfig
from ..htmltext import html_to_text
from .base import CollectContext, CollectedPage

log = logging.getLogger("dic.collector.html")


def collect(source: SourceConfig, ctx: CollectContext) -> list[CollectedPage]:
    pages: list[CollectedPage] = []
    errors: list[Exception] = []
    for url in source.urls:
        try:
            resp = ctx.get(url)
            text, links = html_to_text(resp.text, str(resp.url), source.max_chars)
            if len(text) < 300:
                log.warning(
                    "%s : page presque vide (%d caractères). Elle est peut-être chargée par "
                    "JavaScript : essaie type: playwright.",
                    url,
                    len(text),
                )
            pages.append(CollectedPage(url=url, text=text, links=links))
        except Exception as exc:  # une adresse en échec ne bloque pas les autres
            log.warning("%s : échec (%s)", url, exc)
            errors.append(exc)
    if not pages and errors:
        raise errors[-1]
    return pages
