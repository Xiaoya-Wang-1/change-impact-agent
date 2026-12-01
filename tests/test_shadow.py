"""Shadow runner tests. They need the Pagila database (`make up`), so they skip in CI."""

from pathlib import Path

import pytest

from cia.models import Category

QUERIES = str(Path(__file__).parent.parent / "queries")


def _db_available() -> bool:
    try:
        import psycopg

        from cia.db import conninfo

        with psycopg.connect(conninfo(), connect_timeout=2):
            return True
    except Exception:
        return False


DB = _db_available()
pytestmark = pytest.mark.skipif(not DB, reason="needs the Pagila database (run `make up`)")


def _run(migration: str, **kw):
    from cia.shadow import run_shadow_test

    return run_shadow_test(migration, queries_dir=QUERIES, **kw)


def _names(result) -> set[str]:
    return {f.object_name for f in result.findings}


def test_drop_column_used_by_views_is_hard_break():
    r = _run("ALTER TABLE address DROP COLUMN phone;")
    assert r.category == Category.HARD_BREAK
    assert not r.migration_ok
    assert {"public.customer_list", "public.staff_list"} <= _names(r)


def test_rename_breaks_project_query():
    r = _run("ALTER TABLE film RENAME COLUMN replacement_cost TO rc;")
    assert r.category == Category.HARD_BREAK
    assert "query:inventory_replacement_value" in _names(r)


def test_type_change_that_rounds_is_silent():
    r = _run("ALTER TABLE film ALTER COLUMN replacement_cost TYPE integer;")
    assert r.category == Category.SILENT_CHANGE
    assert "public.film.replacement_cost" in _names(r)


def test_rename_of_view_column_is_safe():
    # Postgres keeps views working when a base column is renamed (pagila-ay-009)
    r = _run("ALTER TABLE address RENAME COLUMN phone TO phone_number;")
    assert r.category == Category.SAFE, r.findings


def test_add_nullable_column_is_safe():
    r = _run("ALTER TABLE customer ADD COLUMN loyalty_tier text;")
    assert r.category == Category.SAFE, r.findings
    assert r.duration_ms < 1000


def test_database_is_unchanged_afterwards():
    from cia.db import connect

    _run("ALTER TABLE film RENAME COLUMN title TO film_title;")
    with connect() as conn:
        cols = {r[0] for r in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = 'film'"
        )}
    assert "title" in cols and "film_title" not in cols


def _has_big_table() -> bool:
    from cia.db import connect

    with connect() as conn:
        return conn.execute("SELECT to_regclass('public.rental_big') IS NOT NULL").fetchone()[0]


@pytest.mark.skipif(not DB or not _has_big_table(), reason="needs rental_big (`make bigtable`)")
def test_check_constraint_takes_blocking_lock():
    r = _run("ALTER TABLE rental_big ADD CONSTRAINT t_chk CHECK (amount >= 0);", lock_ms=0)
    assert r.locks.get("public.rental_big") == "AccessExclusiveLock"
    assert r.category == Category.LOCK_RISK
