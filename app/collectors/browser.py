"""Collecteur pour les pages chargées par JavaScript (Devpost) : navigateur headless Playwright.

Installation (une seule fois) :
    pip install playwright
    playwright install chromium
"""
from __future__ import annotations

import logging

from ..config import SourceConfig
from ..htmltext import html_to_text
from .base import BlockedByRobots, CollectContext, CollectedPage

log = logging.getLogger("dic.collector.browser")


def collect(source: SourceConfig, ctx: CollectContext) -> list[CollectedPage]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:
        raise RuntimeError(
            "Playwright n'est pas installé (pip install playwright && playwright install chromium)"
        ) from exc

    pages: list[CollectedPage] = []
    errors: list[Exception] = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        try:
            context = browser.new_context(user_agent=ctx.user_agent, locale="fr-FR")
            for url in source.urls:
                try:
                    if not ctx.robots.allowed(url):
                        raise BlockedByRobots(f"robots.txt interdit l'accès à {url}")
                    ctx.wait(url)
                    page = context.new_page()
                    page.goto(url, wait_until="networkidle", timeout=45_000)
                    if source.wait_selector:
                        page.wait_for_selector(source.wait_selector, timeout=15_000)
                    for _ in range(4):  # fait défiler pour déclencher le chargement paresseux
                        page.mouse.wheel(0, 4000)
                        page.wait_for_timeout(800)
                    html, final_url = page.content(), page.url
                    page.close()
                    text, links = html_to_text(html, final_url, source.max_chars)
                    if len(text) < 300:
                        log.warning("%s : page presque vide même avec le navigateur", url)
                    pages.append(CollectedPage(url=url, text=text, links=links))
                except Exception as exc:
                    log.warning("%s : échec (%s)", url, exc)
                    errors.append(exc)
        finally:
            browser.close()
    if not pages and errors:
        raise errors[-1]
    return pages
