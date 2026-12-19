from datetime import date, timedelta

import httpx
import pytest
from sqlalchemy import select

from app import pipeline
from app.collectors import CollectContext, CollectedPage
from app.collectors import rss_feed
from app.config import SourceConfig, load_sources
from app.db import Opportunity, SourceRun, session_scope
from app.extractor import _parse_json_list, extract
from app.htmltext import html_to_text
from app.items import Item, compute_status, normalize_item
from app.utils import clean_url, to_date, today_utc


# ---------- utilitaires ----------
def test_clean_url_retire_le_suivi():
    assert clean_url("https://devpost.com/hackathons?utm_source=chatgpt.com") == "https://devpost.com/hackathons"
    assert clean_url("https://x.org/a?id=3&utm_medium=z#top") == "https://x.org/a?id=3"
    assert clean_url("javascript:void(0)") is None


def test_to_date():
    assert to_date("2026-12-19") == date(2026, 12, 19)
    assert to_date("20261219T090000") == date(2026, 12, 19)
    assert to_date("n'importe quoi") is None
    assert to_date(None) is None


def test_sources_yaml_valide_et_nettoye():
    sources = load_sources()
    assert {s.name for s in sources} >= {"CTFtime", "Devpost", "Kaggle", "GDG Bénin", "Tekbot", "IndabaX Bénin", "ASIN"}
    assert all("utm_" not in u for s in sources for u in s.urls)


# ---------- statut / expiration ----------
def test_compute_status():
    today = date(2026, 12, 18)
    assert compute_status(None, None, date(2026, 8, 31), today) == "expired"
    assert compute_status(None, None, date(2026, 12, 18), today) == "open"
    assert compute_status(date(2027, 1, 1), None, None, today) == "open"
    assert compute_status(None, None, None, today) == "open"


# ---------- HTML ----------
def test_html_to_text_garde_les_liens_et_retire_le_bruit():
    html = """<html><body><nav>MENU</nav><script>var x=1</script>
    <main><h1>Hackathon X</h1><a href="/inscription?utm_source=a">S'inscrire</a>
    <a href="#haut">haut</a><a href="/img"></a></main><footer>mentions</footer></body></html>"""
    text, links = html_to_text(html, "https://site.org/page")
    assert "Hackathon X" in text
    assert "S'inscrire <https://site.org/inscription?utm_source=a>" in text
    assert "MENU" not in text and "var x" not in text and "mentions" not in text
    assert links == ["https://site.org/inscription?utm_source=a"]


# ---------- normalisation ----------
def test_normalize_item():
    raw = {"title": "  Hackathon   IA ", "category": "Competition", "url": "/h?utm_source=z",
           "deadline": "2027-01-10", "description": "x" * 5000}
    item = normalize_item(raw, hint="autre", fallback_url="https://site.org/events")
    assert item.title == "Hackathon IA"
    assert item.category == "concours"
    assert item.url == "https://site.org/h"
    assert item.deadline == date(2027, 1, 10)
    assert len(item.description) == 1500
    assert normalize_item({"title": ""}, "autre", "https://a.org") is None


def test_parse_json_list_tolere_les_balises_markdown():
    assert _parse_json_list('```json\n[{"title": "A"}]\n```') == [{"title": "A"}]
    assert _parse_json_list('{"title": "B"}') == [{"title": "B"}]


def test_lien_invente_par_gemini_est_ecarte(monkeypatch):
    from app import extractor
    monkeypatch.setattr(extractor.settings, "gemini_api_key", "fake")
    reponse = ('[{"title": "Vrai", "url": "https://site.org/vrai"},'
               '{"title": "Faux", "url": "https://invente.org/x"}]')
    monkeypatch.setattr(extractor, "_call_gemini", lambda prompt: reponse)
    page = CollectedPage(url="https://site.org/", text="texte", links=["https://site.org/vrai"])
    source = SourceConfig(name="S", type="html", urls=["https://site.org/"])
    items = {i.title: i for i in extract(source, page)}
    assert items["Vrai"].url == "https://site.org/vrai"
    assert items["Faux"].url == "https://site.org/"  # retombe sur l'adresse de la page


# ---------- robots.txt ----------
def _ctx(handler):
    return CollectContext(client=httpx.Client(transport=httpx.MockTransport(handler)))


def test_robots_regles_respectees():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(200, text="User-agent: *\nDisallow: /prive/")
        return httpx.Response(200, text="<html>ok</html>")
    ctx = _ctx(handler)
    assert ctx.robots.allowed("https://a.org/public")
    assert not ctx.robots.allowed("https://a.org/prive/x")


def test_robots_404_autorise_et_500_interdit():
    assert _ctx(lambda r: httpx.Response(404)).robots.allowed("https://a.org/x")
    assert not _ctx(lambda r: httpx.Response(503)).robots.allowed("https://a.org/x")


# ---------- RSS ----------
RSS = b"""<?xml version="1.0"?><rss version="2.0"><channel><title>CTFtime</title>
<item><title>Test CTF 2099</title><link>https://ctftime.org/event/1</link>
<description>&lt;p&gt;Jeopardy CTF&lt;/p&gt;</description>
<start_date>20990110T090000</start_date><finish_date>20990111T090000</finish_date>
<url>https://exemple.org/ctf</url></item></channel></rss>"""


def test_collecteur_rss():
    def handler(request):
        if request.url.path == "/robots.txt":
            return httpx.Response(404)
        return httpx.Response(200, content=RSS)
    source = SourceConfig(name="CTFtime", type="rss", urls=["https://ctftime.org/rss/"], category_hint="ctf")
    pages = rss_feed.collect(source, _ctx(handler))
    items = extract(source, pages[0])
    assert len(items) == 1
    assert items[0].title == "Test CTF 2099"
    assert items[0].category == "ctf"
    assert items[0].description == "Jeopardy CTF"
    assert items[0].start_date == date(2099, 1, 10)
    assert items[0].url == "https://exemple.org/ctf"


# ---------- pipeline complet ----------
def _fake_pipeline(monkeypatch, items_by_run):
    """Simule un collecteur et un extracteur ; items_by_run = liste de listes d'Item."""
    runs = iter(items_by_run)
    source = SourceConfig(name="Fausse source", type="html", urls=["https://faux.org/"], frequency_hours=24)
    monkeypatch.setattr(pipeline, "load_sources", lambda: [source])
    monkeypatch.setattr(pipeline, "COLLECTORS", {"html": lambda s, c: [CollectedPage(url="https://faux.org/", text="x")]})
    monkeypatch.setattr(pipeline, "extract", lambda s, p: next(runs))


def test_pipeline_deduplication_expiration_et_journal(monkeypatch):
    futur = today_utc() + timedelta(days=30)
    passe = today_utc() - timedelta(days=30)
    hackathon = Item(title="Hackathon IA", category="hackathon", url="https://faux.org/h", deadline=futur)
    vieux = Item(title="Vieil événement", url="https://faux.org/v", deadline=passe)
    _fake_pipeline(monkeypatch, [[hackathon, vieux], [hackathon], [Item(title="Hackathon IA", category="hackathon",
                                  url="https://faux.org/h", deadline=futur + timedelta(days=5))]])

    r1 = pipeline.run_all(force=True)[0]
    assert (r1["status"], r1["found"], r1["new"], r1["ignored_expired"]) == ("ok", 2, 1, 1)

    r2 = pipeline.run_all(force=True)[0]  # même annonce : aucun doublon
    assert (r2["new"], r2["updated"]) == (0, 0)

    r3 = pipeline.run_all(force=True)[0]  # date limite repoussée : mise à jour
    assert r3["updated"] == 1

    with session_scope() as s:
        rows = s.scalars(select(Opportunity)).all()
        assert len(rows) == 1 and rows[0].deadline == futur + timedelta(days=5)
        assert len(s.scalars(select(SourceRun)).all()) == 3

        # Le temps passe : la date limite est dépassée -> expirée
        rows[0].deadline = passe
    with session_scope() as s:
        assert pipeline.expire_outdated(s, today_utc()) == [rows[0].id]
        assert s.scalars(select(Opportunity)).one().status == "expired"


def test_source_vide_n_est_pas_une_erreur(monkeypatch):
    _fake_pipeline(monkeypatch, [[]])
    assert pipeline.run_all(force=True)[0]["status"] == "empty"


def test_source_en_erreur_est_journalisee_sans_bloquer(monkeypatch):
    source = SourceConfig(name="Cassée", type="html", urls=["https://faux.org/"])
    monkeypatch.setattr(pipeline, "load_sources", lambda: [source])
    def boom(s, c):
        raise RuntimeError("site en panne")
    monkeypatch.setattr(pipeline, "COLLECTORS", {"html": boom})
    result = pipeline.run_all(force=True)[0]
    assert result["status"] == "error" and "site en panne" in result["error"]
    with session_scope() as s:
        run = s.scalars(select(SourceRun)).one()
        assert run.status == "error"
        # après une erreur, la source redevient due au bout d'1 h seulement
        assert not pipeline.is_due(s, source)


def test_frequence_respectee(monkeypatch):
    _fake_pipeline(monkeypatch, [[Item(title="Une annonce", url="https://faux.org/a")]])
    assert pipeline.run_all()[0]["status"] == "ok"
    assert pipeline.run_all()[0]["status"] == "skipped"  # trop tôt : pas de nouveau passage
