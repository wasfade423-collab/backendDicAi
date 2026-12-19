"""Briques communes aux collecteurs : client HTTP poli, robots.txt, pause entre requêtes."""
from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from urllib.parse import urlsplit
from urllib.robotparser import RobotFileParser

import httpx

from ..config import settings

log = logging.getLogger("dic.collector")


def build_user_agent() -> str:
    contact = f"; {settings.contact_email}" if settings.contact_email else ""
    return f"DIC-Veille-Bot/1.0 (+https://dicsite.onrender.com{contact})"


class BlockedByRobots(Exception):
    """Le fichier robots.txt du site interdit l'accès à cette page."""


@dataclass
class CollectedPage:
    """Résultat d'un collecteur pour une adresse.
    - text/links : page brute, à analyser avec Gemini
    - items      : annonces déjà structurées (RSS, API) : Gemini n'est pas appelé"""

    url: str
    text: str = ""
    links: list[str] = field(default_factory=list)
    items: list[dict] | None = None


class RobotsGuard:
    """Respecte robots.txt (règles de la RFC 9309) :
    200 -> on lit les règles ; 4xx -> tout est permis ; 5xx ou réseau en panne -> on s'abstient."""

    def __init__(self, client: httpx.Client, user_agent: str):
        self.client = client
        self.user_agent = user_agent
        self._cache: dict[str, RobotFileParser] = {}

    def allowed(self, url: str) -> bool:
        parts = urlsplit(url)
        base = f"{parts.scheme}://{parts.netloc}"
        parser = self._cache.get(base)
        if parser is None:
            parser = self._load(base)
            self._cache[base] = parser
        return parser.can_fetch(self.user_agent, url)

    def _load(self, base: str) -> RobotFileParser:
        parser = RobotFileParser()
        try:
            resp = self.client.get(f"{base}/robots.txt")
        except httpx.HTTPError as exc:
            log.warning("robots.txt illisible pour %s (%s) : on s'abstient", base, exc)
            parser.disallow_all = True
            return parser
        if resp.status_code == 200:
            parser.parse(resp.text.splitlines())
        elif 400 <= resp.status_code < 500:
            parser.allow_all = True
        else:
            log.warning("robots.txt de %s : erreur %s, on s'abstient", base, resp.status_code)
            parser.disallow_all = True
        return parser


class CollectContext:
    """Partagé par tous les collecteurs d'un passage : un seul client HTTP et un cache robots.txt."""

    def __init__(self, client: httpx.Client | None = None):
        self.user_agent = build_user_agent()
        self.client = client or httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept-Language": "fr,en;q=0.8"},
            timeout=httpx.Timeout(20.0),
            follow_redirects=True,
        )
        self.robots = RobotsGuard(self.client, self.user_agent)
        self._last_request: dict[str, float] = {}

    def wait(self, url: str) -> None:
        """Pause entre deux requêtes vers le même site."""
        host = urlsplit(url).netloc
        last = self._last_request.get(host)
        if last is not None:
            delta = time.monotonic() - last
            if delta < settings.request_delay:
                time.sleep(settings.request_delay - delta)
        self._last_request[host] = time.monotonic()

    def get(self, url: str, **kwargs) -> httpx.Response:
        if not self.robots.allowed(url):
            raise BlockedByRobots(f"robots.txt interdit l'accès à {url}")
        for attempt in range(3):
            self.wait(url)
            try:
                resp = self.client.get(url, **kwargs)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(2**attempt * 3)
                    continue
                resp.raise_for_status()
                return resp
            except httpx.TransportError:
                if attempt == 2:
                    raise
                time.sleep(2**attempt * 3)
        raise RuntimeError("inatteignable")

    def close(self) -> None:
        self.client.close()
