"""Training data for Cassandra's risk model.  Owner: Sagar Mittal

    uv run cia generate --dry-run          # just count the changes it would test
    uv run cia generate --skip-big          # quick run without rental_big
    uv run cia generate                     # everything -> data/training.csv

How it works:
1. read every column of every table in Pagila (type, nullable, primary/foreign key, table size)
2. build many changes from templates (rename, drop, change type, SET NOT NULL, add column,
   add CHECK with and without NOT VALID, create index), applied to every table/column
3. run each one through run_shadow_test() on ONE shadow copy (each test is rolled back)
4. write one CSV row per change

CSV columns
  features (known BEFORE running the change, so the model may use them):
    id, change_type, table_name, column_name, from_type, to_type, from_family, to_family,
    table_rows, column_nullable, column_has_default, in_primary_key, in_foreign_key,
    n_dependents, n_direct_dependents, max_depth, migration
  outcome (what the shadow test saw; shadow_category is the LABEL to predict):
    shadow_category, shadow_ok, shadow_ms, shadow_lock, shadow_n_findings, shadow_error

Don't use the shadow_* columns as model inputs: they only exist after running the change.
"""

from __future__ import annotations

import csv
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import psycopg

from cia.db import connect
from cia.shadow.copy import shadow_db
from cia.shadow.runner import DEFAULT_LOCK_MS, ShadowError, run_shadow_test

BIG_TABLES = {"rental_big"}

FIELDS = [
    "id", "change_type", "table_name", "column_name", "from_type", "to_type",
    "from_family", "to_family", "table_rows", "column_nullable", "column_has_default",
    "in_primary_key", "in_foreign_key", "n_dependents", "n_direct_dependents", "max_depth",
    "migration",
    "shadow_category", "shadow_ok", "shadow_ms", "shadow_lock", "shadow_n_findings", "shadow_error",
]


@dataclass(frozen=True)
class Column:
    table: str
    name: str
    type: str  # as Postgres prints it, e.g. "numeric(5,2)"
    nullable: bool = True
    has_default: bool = False
    in_primary_key: bool = False
    in_foreign_key: bool = False


@dataclass(frozen=True)
class Change:
    id: str
    change_type: str
    table: str
    column: str  # "" for table-level changes (add column)
    from_type: str
    to_type: str
    migration: str


# ---------------------------------------------------------------- types


def type_family(t: str) -> str:
    t = t.lower()
    if t in ("smallint", "integer", "bigint"):
        return "integer"
    if t.startswith("numeric") or t in ("real", "double precision"):
        return "numeric"
    if t == "text" or t.startswith(("character varying", "character(")):
        return "text"
    if t.startswith(("timestamp", "date")):
        return "time"
    if t == "boolean":
        return "boolean"
    return "other" if t else ""


def type_targets(t: str) -> list[str]:
    """Types we try changing a column of type `t` to (only casts Postgres does automatically)."""
    t = t.lower()
    if m := re.fullmatch(r"numeric\((\d+),(\d+)\)", t):
        p, s = int(m.group(1)), int(m.group(2))
        out = ["integer", f"numeric({p + 4},{s})", "numeric"]  # rounds, widens, unconstrained
        if s > 0:
            out.append(f"numeric({p},{s - 1})")  # loses a decimal place
        return out + ["text"]
    return {
        "numeric": ["integer", "numeric(10,2)", "text"],
        "smallint": ["integer", "bigint", "text"],
        "integer": ["bigint", "smallint", "numeric", "text"],
        "bigint": ["integer", "numeric", "text"],
        "text": ["character varying(10)", "character varying(255)"],
        "timestamp with time zone": ["timestamp without time zone", "date", "text"],
        "timestamp without time zone": ["timestamp with time zone", "date"],
        "date": ["timestamp without time zone", "text"],
    }.get(t) or (["text", "character varying(5)"] if t.startswith(("character varying", "character(")) else [])


# ---------------------------------------------------------------- building the changes


def candidate_changes(columns: Iterable[Column]) -> list[Change]:
    """Every change the generator tests, built from templates. No database needed."""
    columns = list(columns)
    out: list[tuple[str, str, str, str, str, str]] = []

    def add(kind, table, col, from_t, to_t, sql):
        out.append((kind, table, col, from_t, to_t, sql))

    for c in columns:
        t, n = c.table, c.name
        add("rename_column", t, n, c.type, c.type, f"ALTER TABLE {t} RENAME COLUMN {n} TO {n}_renamed;")
        add("drop_column", t, n, c.type, "", f"ALTER TABLE {t} DROP COLUMN {n};")
        for to in type_targets(c.type):
            add("alter_type", t, n, c.type, to, f"ALTER TABLE {t} ALTER COLUMN {n} TYPE {to};")
        if c.nullable:
            add("set_not_null", t, n, c.type, c.type, f"ALTER TABLE {t} ALTER COLUMN {n} SET NOT NULL;")
        if not c.in_primary_key and type_family(c.type) != "other":
            add("create_index", t, n, c.type, c.type, f"CREATE INDEX gen_idx_{t}_{n} ON {t} ({n});")
        if type_family(c.type) in ("integer", "numeric"):
            chk = f"ALTER TABLE {t} ADD CONSTRAINT gen_chk_{t}_{n} CHECK ({n} >= 0)"
            add("add_check", t, n, c.type, c.type, chk + ";")
            add("add_check_not_valid", t, n, c.type, c.type, chk + " NOT VALID;")

    for t in sorted({c.table for c in columns}):
        add("add_column", t, "", "", "text", f"ALTER TABLE {t} ADD COLUMN gen_note text;")
        add("add_column_default", t, "", "", "boolean",
            f"ALTER TABLE {t} ADD COLUMN gen_flag boolean DEFAULT false;")
        add("add_column_volatile_default", t, "", "", "timestamp with time zone",
            f"ALTER TABLE {t} ADD COLUMN gen_ts timestamptz DEFAULT clock_timestamp();")

    return [Change(f"gen-{i:04d}", *row) for i, row in enumerate(out, start=1)]


_COLUMNS_SQL = """
SELECT c.relname, a.attname, format_type(a.atttypid, a.atttypmod), NOT a.attnotnull, a.atthasdef
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
WHERE n.nspname = 'public' AND c.relkind IN ('r', 'p') AND NOT c.relispartition
ORDER BY c.relname, a.attnum
"""

_KEYS_SQL = """
SELECT c.relname, a.attname, con.contype
FROM pg_constraint con
JOIN pg_class c     ON c.oid = con.conrelid
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum = ANY (con.conkey)
WHERE n.nspname = 'public' AND con.contype IN ('p', 'f')
"""


def column_metadata(conn: psycopg.Connection) -> list[Column]:
    """Types, defaults and keys for the columns of public tables."""
    keys = {(t, a, k) for t, a, k in conn.execute(_KEYS_SQL)}
    return [
        Column(t, a, typ, nullable, has_def, (t, a, "p") in keys, (t, a, "f") in keys)
        for t, a, typ, nullable, has_def in conn.execute(_COLUMNS_SQL)
    ]


def load_columns(conn: psycopg.Connection) -> tuple[list[Column], dict[str, int]]:
    """All columns of all public tables, plus the exact row count of each table."""
    columns = column_metadata(conn)
    rows = {t: conn.execute(f'SELECT count(*) FROM public."{t}"').fetchone()[0]
            for t in sorted({c.table for c in columns})}
    return columns, rows


# ---------------------------------------------------------------- running


def _lineage(conn, queries_dir):
    from cia.lineage import LineageGraph

    return LineageGraph.from_database(conn, queries_dir=queries_dir)


def _features(graph, change: Change) -> dict[str, int]:
    target = f"public.{change.table}" + (f".{change.column}" if change.column else "")
    try:
        return graph.features(target)
    except KeyError:
        return {"n_dependents": 0, "n_direct_dependents": 0, "max_depth": 0}


def change_features(change: Change, column: Column | None, table_rows: int, graph) -> dict:
    """Facts available before a migration runs. Shared with the ML predictor."""
    return {
        "change_type": change.change_type,
        "from_type": change.from_type,
        "to_type": change.to_type,
        "from_family": type_family(change.from_type),
        "to_family": type_family(change.to_type),
        "table_rows": table_rows,
        "column_nullable": int(column.nullable) if column else "",
        "column_has_default": int(column.has_default) if column else "",
        "in_primary_key": int(column.in_primary_key) if column else 0,
        "in_foreign_key": int(column.in_foreign_key) if column else 0,
        **_features(graph, change),
    }


def run_changes(
    changes: list[Change],
    columns: dict[tuple[str, str], Column],
    table_rows: dict[str, int],
    dbname: str | None,
    queries_dir: str | None,
    lock_ms: float,
) -> Iterator[dict]:
    """Run every change on `dbname` and yield one CSV row (dict) per change."""
    with connect(dbname) as conn:
        graph = _lineage(conn, queries_dir)

    for ch in changes:
        col = columns.get((ch.table, ch.column))
        row = {
            "id": ch.id, "table_name": ch.table, "column_name": ch.column,
            **change_features(ch, col, table_rows.get(ch.table, 0), graph),
            "migration": ch.migration,
        }
        try:
            r = run_shadow_test(ch.migration, dbname=dbname, queries_dir=queries_dir, lock_ms=lock_ms)
            row.update(
                shadow_category=r.category.value, shadow_ok=int(r.migration_ok),
                shadow_ms=round(r.duration_ms, 1), shadow_lock=r.locks.get(f"public.{ch.table}", ""),
                shadow_n_findings=len(r.findings), shadow_error=r.error[:200],
            )
        except (ShadowError, psycopg.Error) as e:  # the test itself couldn't run: no label
            row.update(shadow_category="", shadow_ok="", shadow_ms="", shadow_lock="",
                       shadow_n_findings="", shadow_error=f"TEST FAILED: {str(e).splitlines()[0][:200]}")
        yield row


def generate(
    out: str | Path = "data/training.csv",
    limit: int | None = None,
    seed: int = 0,
    skip_big: bool = False,
    use_copy: bool = True,
    queries_dir: str | None = "queries",
    lock_ms: float = DEFAULT_LOCK_MS,
    dry_run: bool = False,
    progress: Callable[[str], None] = print,
) -> int:
    """Build the changes, run them, write the CSV. Returns the number of rows written."""
    with connect() as conn:
        cols, table_rows = load_columns(conn)
    if skip_big:
        cols = [c for c in cols if c.table not in BIG_TABLES]
    changes = candidate_changes(cols)
    if limit is not None and limit < len(changes):
        changes = sorted(random.Random(seed).sample(changes, limit), key=lambda c: c.id)

    counts = Counter(c.change_type for c in changes)
    progress(f"{len(changes)} changes on {len({c.table for c in cols})} tables:")
    for kind, n in sorted(counts.items()):
        progress(f"  {kind:28} {n}")
    if dry_run:
        return 0

    by_key = {(c.table, c.name): c for c in cols}
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)

    def write_all(dbname: str | None) -> int:
        n = 0
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            for row in run_changes(changes, by_key, table_rows, dbname, queries_dir, lock_ms):
                writer.writerow(row)
                f.flush()  # keep what we have if it stops halfway
                n += 1
                progress(f"[{n}/{len(changes)}] {row['change_type']:28} "
                         f"{row['table_name']}.{row['column_name'] or '*'} -> "
                         f"{row['shadow_category'] or 'TEST FAILED'} ({row['shadow_ms']} ms)")
        return n

    if not use_copy:
        n = write_all(None)
    else:
        progress("creating shadow copy of pagila ...")
        with shadow_db("pagila") as name:
            n = write_all(name)
    progress(f"wrote {n} rows to {path}")
    return n
