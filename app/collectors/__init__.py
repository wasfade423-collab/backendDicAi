"""Registre des collecteurs : le champ `type` de sources.yaml choisit la fonction."""
from . import browser, kaggle_api, rss_feed, static_html
from .base import BlockedByRobots, CollectContext, CollectedPage

COLLECTORS = {
    "html": static_html.collect,
    "rss": rss_feed.collect,
    "playwright": browser.collect,
    "kaggle_api": kaggle_api.collect,
}

__all__ = ["COLLECTORS", "BlockedByRobots", "CollectContext", "CollectedPage"]
