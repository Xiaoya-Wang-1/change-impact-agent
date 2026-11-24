"""Command-line entry point:  uv run cia <command>"""

from __future__ import annotations

import argparse
import sys

from cia.models import load_testset


def cmd_check(_: argparse.Namespace) -> int:
    """Confirm the database is up and Pagila is loaded."""
    from cia.db import connect

    with connect() as conn:
        version = conn.execute("SHOW server_version").fetchone()[0]
        tables = conn.execute(
            "SELECT count(*) FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_type = 'BASE TABLE'"
        ).fetchone()[0]
        views = [r[0] for r in conn.execute(
            "SELECT viewname FROM pg_views WHERE schemaname = 'public' ORDER BY 1"
        )]
        big = conn.execute("SELECT to_regclass('public.rental_big') IS NOT NULL").fetchone()[0]
    print(f"Postgres {version}: {tables} tables, {len(views)} views")
    print("views:", ", ".join(views))
    print("rental_big:", "present" if big else "missing (run `make bigtable`)")
    return 0


def cmd_testset(args: argparse.Namespace) -> int:
    """Validate and summarize the hand-written test set."""
    cases = load_testset(args.dir)
    counts: dict[str, int] = {}
    for c in cases:
        counts[c.category.value] = counts.get(c.category.value, 0) + 1
    print(f"{len(cases)} test cases ({sum(c.verified for c in cases)} verified)")
    for cat, n in sorted(counts.items()):
        print(f"  {cat:14} {n}")
    return 0


def cmd_analyze(args: argparse.Namespace) -> int:
    print(f"TODO (Xiaoya): analyze {args.migration} and print the impact report")
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cia", description="Change Impact Agent")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="check the database connection").set_defaults(func=cmd_check)

    p = sub.add_parser("testset", help="validate the test set")
    p.add_argument("--dir", default="eval/testset")
    p.set_defaults(func=cmd_testset)

    p = sub.add_parser("analyze", help="analyze a migration file")
    p.add_argument("migration")
    p.set_defaults(func=cmd_analyze)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
