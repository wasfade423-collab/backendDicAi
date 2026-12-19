"""Chaîne complète : collecte -> extraction -> déduplication -> stockage -> expiration."""
from __future__ import annotations

import logging
import threading
from datetime import date, timedelta

from sqlalchemy import select

from .collectors import COLLECTORS, CollectContext
from .config import SourceConfig, load_sources
from .db import Opportunity, SourceRun, opp_to_dict, session_scope
from .extractor import extract
from .items import Item, compute_status
from .utils import today_utc, utcnow
from .vectorstore import get_vectorstore

log = logging.getLogger("dic.pipeline")
_run_lock = threading.Lock()


def is_running() -> bool:
    return _run_lock.locked()


def is_due(session, source: SourceConfig) -> bool:
    """Une source est à visiter si son dernier passage date de plus de `frequency_hours`
    (1 h seulement après une erreur, pour réessayer sans harceler le site)."""
    last = session.scalar(
        select(SourceRun).where(SourceRun.source == source.name).order_by(SourceRun.run_at.desc()).limit(1)
    )
    if last is None:
        return True
    wait = timedelta(hours=1) if last.status == "error" else timedelta(hours=source.frequency_hours)
    return utcnow() - last.run_at >= wait - timedelta(minutes=5)


def upsert(session, source_name: str, item: Item, today: date) -> tuple[str, Opportunity | None]:
    """Retourne ('new' | 'updated' | 'unchanged' | 'ignored', annonce)."""
    fingerprint = item.fingerprint(source_name)
    status = compute_status(item.start_date, item.end_date, item.deadline, today)
    existing = session.scalar(select(Opportunity).where(Opportunity.fingerprint == fingerprint))
    now = utcnow()

    if existing is None:
        if status == "expired":
            return "ignored", None  # inutile de stocker une annonce déjà périmée
        opp = Opportunity(
            fingerprint=fingerprint,
            content_hash=item.content_hash(),
            source=source_name,
            title=item.title,
            category=item.category,
            description=item.description,
            url=item.url,
            location=item.location,
            start_date=item.start_date,
            end_date=item.end_date,
            deadline=item.deadline,
            status=status,
            first_seen_at=now,
            last_seen_at=now,
            updated_at=now,
        )
        session.add(opp)
        session.flush()
        return "new", opp

    existing.last_seen_at = now
    new_hash = item.content_hash()
    if new_hash != existing.content_hash:
        existing.content_hash = new_hash
        existing.category = item.category
        existing.description = item.description or existing.description
        existing.location = item.location
        existing.start_date = item.start_date
        existing.end_date = item.end_date
        existing.deadline = item.deadline
        existing.status = status
        existing.updated_at = now
        return "updated", existing
    return "unchanged", existing


def run_source(session, source: SourceConfig, ctx: CollectContext, today: date) -> dict:
    run = SourceRun(source=source.name, run_at=utcnow(), status="ok")
    summary = {"source": source.name, "status": "ok", "found": 0, "new": 0, "updated": 0,
               "ignored_expired": 0, "error": None, "_changed": []}
    try:
        pages = COLLECTORS[source.type](source, ctx)
        items: list[Item] = []
        page_errors: list[Exception] = []
        for page in pages:
            try:
                items.extend(extract(source, page))
            except Exception as exc:
                log.warning("%s : extraction impossible pour %s (%s)", source.name, page.url, exc)
                page_errors.append(exc)
        if not items and page_errors:
            raise page_errors[-1]
    except Exception as exc:
        run.status = "error"
        run.error = f"{type(exc).__name__}: {exc}"[:2000]
        session.add(run)
        summary.update(status="error", error=run.error)
        log.error("%s : erreur (%s)", source.name, run.error)
        return summary

    unique = {item.fingerprint(source.name): item for item in items}
    for item in unique.values():
        result, opp = upsert(session, source.name, item, today)
        if result == "new":
            summary["new"] += 1
            summary["_changed"].append(opp_to_dict(opp))
        elif result == "updated":
            summary["updated"] += 1
            summary["_changed"].append(opp_to_dict(opp))
        elif result == "ignored":
            summary["ignored_expired"] += 1

    run.found = summary["found"] = len(unique)
    run.new_count, run.updated_count = summary["new"], summary["updated"]
    run.ignored_expired = summary["ignored_expired"]
    run.status = summary["status"] = "ok" if unique else "empty"
    session.add(run)
    log.info("%s : %d trouvée(s), %d nouvelle(s), %d mise(s) à jour, %d déjà expirée(s)",
             source.name, run.found, run.new_count, run.updated_count, run.ignored_expired)
    return summary


def expire_outdated(session, today: date) -> list[int]:
    """Passe en 'expired' les annonces ouvertes dont la date de référence est dépassée."""
    expired_ids = []
    for opp in session.scalars(select(Opportunity).where(Opportunity.status == "open")):
        if compute_status(opp.start_date, opp.end_date, opp.deadline, today) == "expired":
            opp.status = "expired"
            expired_ids.append(opp.id)
    return expired_ids


def run_all(*, force: bool = False, only: str | None = None) -> list[dict]:
    sources = load_sources()
    if only:
        sources = [s for s in sources if s.name.lower() == only.lower()]
        if not sources:
            raise ValueError(f"Source inconnue : {only}")
    today = today_utc()
    results: list[dict] = []
    vectorstore = get_vectorstore()
    ctx = CollectContext()
    try:
        for source in sources:
            if not source.enabled:
                continue
            with session_scope() as session:
                if not force and not is_due(session, source):
                    results.append({"source": source.name, "status": "skipped"})
                    continue
                try:
                    summary = run_source(session, source, ctx, today)
                except Exception as exc:  # panne de base de données, etc.
                    log.exception("%s : échec inattendu", source.name)
                    results.append({"source": source.name, "status": "error", "error": str(exc)})
                    continue
            changed = summary.pop("_changed")
            if vectorstore and changed:
                try:
                    vectorstore.upsert(changed)
                except Exception as exc:
                    log.error("Indexation vectorielle impossible : %s", exc)
            results.append(summary)

        with session_scope() as session:
            expired_ids = expire_outdated(session, today)
        if expired_ids:
            log.info("%d annonce(s) passée(s) en 'expirée'", len(expired_ids))
            if vectorstore:
                try:
                    vectorstore.delete(expired_ids)
                except Exception as exc:
                    log.error("Suppression vectorielle impossible : %s", exc)
    finally:
        ctx.close()
    return results


def guarded_run(force: bool = False, only: str | None = None) -> list[dict] | None:
    """Lance un passage, sauf s'il y en a déjà un en cours (évite les doublons)."""
    if not _run_lock.acquire(blocking=False):
        log.info("Un passage est déjà en cours, celui-ci est ignoré")
        return None
    try:
        return run_all(force=force, only=only)
    except Exception:
        log.exception("Passage de veille interrompu")
        return None
    finally:
        _run_lock.release()


def reindex_all() -> int:
    """Reconstruit ChromaDB à partir de MySQL (utile si le disque a été réinitialisé)."""
    vectorstore = get_vectorstore()
    if not vectorstore:
        raise RuntimeError("Base vectorielle désactivée ou indisponible (ENABLE_VECTORSTORE=true ?)")
    with session_scope() as session:
        rows = [opp_to_dict(o) for o in session.scalars(select(Opportunity).where(Opportunity.status == "open"))]
    vectorstore.upsert(rows)
    return len(rows)
