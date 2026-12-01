"""Training-data generator. Most tests need no database; the last one runs a few real changes."""

import csv
from pathlib import Path

import pytest

from cia.shadow.generate import FIELDS, Column, candidate_changes, type_family, type_targets

QUERIES = str(Path(__file__).parent.parent / "queries")

COLUMNS = [
    Column("film", "film_id", "integer", nullable=False, has_default=True, in_primary_key=True),
    Column("film", "replacement_cost", "numeric(5,2)", nullable=False),
    Column("film", "description", "text"),
    Column("film", "rating", "mpaa_rating"),
]


def test_type_targets_numeric():
    targets = type_targets("numeric(5,2)")
    assert {"integer", "numeric(9,2)", "numeric(5,1)", "text"} <= set(targets)


def test_type_targets_unknown_type_is_skipped():
    assert type_targets("mpaa_rating") == []
    assert type_family("mpaa_rating") == "other"


def test_candidate_changes():
    changes = candidate_changes(COLUMNS)
    kinds = [(c.change_type, c.column) for c in changes]
    assert ("alter_type", "replacement_cost") in kinds
    assert ("set_not_null", "description") in kinds
    assert ("set_not_null", "replacement_cost") not in kinds  # already NOT NULL
    assert ("create_index", "film_id") not in kinds  # primary key already has an index
    assert ("add_check_not_valid", "replacement_cost") in kinds
    assert ("add_column", "") in kinds
    assert len({c.id for c in changes}) == len(changes)


def _db_available() -> bool:
    try:
        import psycopg

        from cia.db import conninfo

        with psycopg.connect(conninfo(), connect_timeout=2):
            return True
    except Exception:
        return False


@pytest.mark.skipif(not _db_available(), reason="needs the Pagila database (run `make up`)")
def test_generate_small_sample(tmp_path):
    from cia.shadow.generate import generate

    out = tmp_path / "training.csv"
    n = generate(out, limit=5, skip_big=True, use_copy=False, queries_dir=QUERIES, progress=lambda _: None)
    rows = list(csv.DictReader(out.open()))
    assert n == 5 and len(rows) == 5
    assert list(rows[0].keys()) == FIELDS
    assert all(r["shadow_category"] for r in rows)
