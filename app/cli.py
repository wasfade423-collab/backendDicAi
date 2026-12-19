"""Lancer la veille à la main :
    python -m app.cli run                 # sources à jour selon leur fréquence
    python -m app.cli run --force         # toutes les sources, tout de suite
    python -m app.cli run --source Tekbot --force
    python -m app.cli status              # état des sources
    python -m app.cli list                # annonces ouvertes
    python -m app.cli reindex             # reconstruit ChromaDB depuis la base
"""
from __future__ import annotations

import argparse
import json

from sqlalchemy import select

from .config import load_sources
from .db import Opportunity, SourceRun, init_db, opp_to_dict, session_scope
from .logging_setup import setup_logging
from .pipeline import reindex_all, run_all


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)
    run = sub.add_parser("run", help="lancer un passage de veille")
    run.add_argument("--force", action="store_true", help="ignore la fréquence des sources")
    run.add_argument("--source", help="nom d'une seule source")
    sub.add_parser("status", help="dernier passage de chaque source")
    sub.add_parser("list", help="annonces ouvertes")
    sub.add_parser("reindex", help="reconstruit ChromaDB")
    args = parser.parse_args()

    init_db()
    if args.cmd == "run":
        for r in run_all(force=args.force, only=args.source):
            print(json.dumps(r, ensure_ascii=False))
    elif args.cmd == "status":
        with session_scope() as session:
            for s in load_sources():
                last = session.scalar(
                    select(SourceRun).where(SourceRun.source == s.name).order_by(SourceRun.run_at.desc()).limit(1)
                )
                if last:
                    print(f"{s.name:15} {last.status:6} trouvées={last.found} nouvelles={last.new_count} "
                          f"({last.run_at:%Y-%m-%d %H:%M} UTC) {last.error or ''}")
                else:
                    print(f"{s.name:15} jamais visitée")
    elif args.cmd == "list":
        with session_scope() as session:
            rows = session.scalars(
                select(Opportunity).where(Opportunity.status == "open")
                .order_by(Opportunity.deadline.is_(None), Opportunity.deadline)
            )
            for o in rows:
                d = opp_to_dict(o)
                print(f"[{d['source']}] {d['title']} | {d['category']} | limite={d['deadline']} | {d['url']}")
    elif args.cmd == "reindex":
        print(f"{reindex_all()} annonce(s) réindexée(s)")


if __name__ == "__main__":
    main()
