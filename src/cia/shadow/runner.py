"""Run a migration on a shadow database and record what really happens.  Owner: Sagar Mittal

    from cia.shadow import run_shadow_test
    result = run_shadow_test("ALTER TABLE film ALTER COLUMN replacement_cost TYPE integer;")
    result.category    # Category.SILENT_CHANGE
    result.findings    # [Finding(object_name="public.film.replacement_cost", ...), ...]

Everything happens inside ONE transaction that is always rolled back, so the
database ends exactly as it started (DDL is transactional in Postgres). Steps:

1. run every dependent (the views + the project SQL in queries/) and fingerprint the rows
2. fingerprint the values of every column the migration alters (ALTER COLUMN ... TYPE)
3. apply the migration, timing it and noting which table locks it holds
4. run the dependents and fingerprints again, and compare
5. ROLLBACK

Deciding the category:
- the migration itself fails, or a dependent query fails afterwards  -> hard_break
- a dependent query, or an altered column, returns different values -> silent_change
- a blocking lock held for at least `lock_ms`                       -> lock_risk
- nothing above                                                      -> safe
"""

from __future__ import annotations

import re
import time
from collections import Counter
from dataclasses import dataclass, field

import psycopg
from psycopg import sql

from cia.db import connect
from cia.lineage.changes import changed_objects
from cia.lineage.parse import DEFAULT_SCHEMA
from cia.lineage.sources import load_queries
from cia.models import Category, Finding, ImpactReport

SOURCE = "shadow"

# Postgres table lock modes, weakest to strongest ("Table-Level Locks" in the Postgres docs).
LOCK_ORDER = [
    "AccessShareLock", "RowShareLock", "RowExclusiveLock", "ShareUpdateExclusiveLock",
    "ShareLock", "ShareRowExclusiveLock", "ExclusiveLock", "AccessExclusiveLock",
]
# These block normal writes; AccessExclusiveLock blocks reads too.
BLOCKING_LOCKS = set(LOCK_ORDER[4:])

# A blocking lock held at least this long counts as lock_risk. Our laptop tables are small, so
# calibrate this with `cia shadow --all` (it prints each migration's time).
DEFAULT_LOCK_MS = 100.0

RISK_SCORE = {Category.SAFE: 0.0, Category.LOCK_RISK: 50.0, Category.SILENT_CHANGE: 70.0,
              Category.HARD_BREAK: 100.0}


class ShadowError(RuntimeError):
    """The test itself could not run (not a property of the migration)."""


@dataclass
class Outcome:
    """Result of running one query (or fingerprinting one column)."""

    ok: bool
    rows: int = 0
    digest: object = None  # Counter of rows (order ignored), or (count, md5) for a column
    error: str = ""


@dataclass
class ShadowResult:
    category: Category
    findings: list[Finding] = field(default_factory=list)
    migration_ok: bool = True
    error: str = ""  # why the migration failed, if it did
    duration_ms: float = 0.0  # how long the migration itself took
    locks: dict[str, str] = field(default_factory=dict)  # table -> strongest lock mode held
    table_rows: dict[str, int] = field(default_factory=dict)  # estimated rows of locked tables
    checked: list[str] = field(default_factory=list)  # dependents that were compared
    note: str = ""

    @property
    def blocking_locks(self) -> dict[str, str]:
        return {t: m for t, m in self.locks.items() if m in BLOCKING_LOCKS}

    def to_report(self, change_id: str = "", approach: str = SOURCE) -> ImpactReport:
        return ImpactReport(
            change_id=change_id,
            approach=approach,
            category=self.category,
            findings=list(self.findings),
            risk_score=RISK_SCORE[self.category],
            explanation=self.note or f"Shadow test: {self.category.value}.",
        )


# ---------------------------------------------------------------- helpers


def _short(e: BaseException) -> str:
    text = str(e).strip()
    return text.splitlines()[0] if text else type(e).__name__


def _hashable(v: object) -> object:
    """Rows go into a Counter, so lists/dicts (arrays, json) are turned into tuples."""
    if isinstance(v, (list, tuple)):
        return tuple(_hashable(x) for x in v)
    if isinstance(v, dict):
        return tuple(sorted((str(k), _hashable(x)) for k, x in v.items()))
    try:
        hash(v)
        return v
    except TypeError:
        return repr(v)


def _run_query(conn: psycopg.Connection, query) -> Outcome:
    """Run a query inside a savepoint, so an error doesn't end the outer transaction."""
    try:
        with conn.transaction():
            cur = conn.execute(query)
            rows = cur.fetchall() if cur.description else []
    except psycopg.errors.LockNotAvailable as e:
        raise ShadowError(_lock_hint(e)) from e
    except psycopg.Error as e:
        return Outcome(False, error=_short(e))
    return Outcome(True, len(rows), Counter(tuple(_hashable(v) for v in r) for r in rows))


_FINGERPRINT = (
    "SELECT count(*), md5(coalesce(string_agg(v, E'\\x1f' ORDER BY v), '')) "
    "FROM (SELECT coalesce({col}::text, '<null>') AS v FROM {schema}.{table}) AS x"
)


def _fingerprint(conn: psycopg.Connection, column: str) -> Outcome:
    """Row count + md5 of all values of `schema.table.column` (order ignored)."""
    schema, table, col = column.rsplit(".", 2)
    query = sql.SQL(_FINGERPRINT).format(
        col=sql.Identifier(col), schema=sql.Identifier(schema), table=sql.Identifier(table)
    )
    out = _run_query(conn, query)
    if out.ok and out.digest:
        count, md5 = next(iter(out.digest))
        out.rows, out.digest = count, (count, md5)
    return out


def _lock_hint(e: BaseException) -> str:
    return (f"{_short(e)}. Another session is holding a lock on this table "
            "(an open `make psql`, a teammate's script?). Close it and try again.")


_LOCKS_SQL = """
SELECT n.nspname || '.' || c.relname, l.mode, greatest(c.reltuples, 0)::bigint
FROM pg_locks l
JOIN pg_class c     ON c.oid = l.relation
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE l.pid = pg_backend_pid() AND l.granted AND c.relkind IN ('r', 'p') AND NOT c.relispartition
  AND n.nspname NOT IN ('pg_catalog', 'information_schema')
"""


def _locks(conn: psycopg.Connection) -> tuple[dict[str, str], dict[str, int]]:
    """Strongest lock this transaction holds on each table, plus estimated row counts."""
    locks: dict[str, str] = {}
    rows: dict[str, int] = {}
    rank = {m: i for i, m in enumerate(LOCK_ORDER)}
    for table, mode, n in conn.execute(_LOCKS_SQL):
        if rank.get(mode, -1) > rank.get(locks.get(table, ""), -1):
            locks[table] = mode
        rows[table] = n
    return locks, rows


_DEPENDS = re.compile(r"\bview \"?([\w$.]+)\"? depends on", re.I)


def _blocked_by(e: psycopg.Error) -> list[str]:
    """Views named in Postgres's 'DETAIL: view X depends on column Y' message."""
    detail = getattr(e.diag, "message_detail", None) or ""
    names = [n.lower() if "." in n else f"{DEFAULT_SCHEMA}.{n.lower()}" for n in _DEPENDS.findall(detail)]
    return list(dict.fromkeys(names))


def dependents(conn: psycopg.Connection, queries_dir: str | None = "queries") -> dict[str, object]:
    """Everything whose results we compare: every view in `public` + project SQL files."""
    deps: dict[str, object] = {}
    for (name,) in conn.execute(
        "SELECT viewname FROM pg_views WHERE schemaname = %s ORDER BY 1", (DEFAULT_SCHEMA,)
    ):
        deps[f"{DEFAULT_SCHEMA}.{name}"] = sql.SQL("SELECT * FROM {}.{}").format(
            sql.Identifier(DEFAULT_SCHEMA), sql.Identifier(name)
        )
    if queries_dir:
        deps.update(load_queries(queries_dir))
    return deps


# ---------------------------------------------------------------- main entry point


def run_shadow_test(
    migration: str,
    dbname: str | None = None,
    queries_dir: str | None = "queries",
    lock_ms: float = DEFAULT_LOCK_MS,
    lock_timeout: str = "5s",
    statement_timeout: str = "10min",
) -> ShadowResult:
    """Apply `migration` on `dbname` inside a rolled-back transaction and report what happened.

    `dbname=None` uses PGDATABASE (pagila). It is safe either way because of the rollback,
    but the CLI runs on a shadow copy (cia.shadow.shadow_db) as an extra safety layer.
    """
    changes = changed_objects(migration)
    altered = [c.target for c in changes if c.action == "alter_column"]
    first_target = changes[0].target if changes else "migration"

    with connect(dbname) as conn:
        conn.execute(sql.SQL("SET lock_timeout = {}").format(sql.Literal(lock_timeout)))
        conn.execute(sql.SQL("SET statement_timeout = {}").format(sql.Literal(statement_timeout)))
        deps = dependents(conn, queries_dir)

        with conn.transaction(force_rollback=True):  # always ROLLBACK at the end
            before = {name: _run_query(conn, q) for name, q in deps.items()}
            cols_before = {c: _fingerprint(conn, c) for c in altered}

            start = time.perf_counter()
            try:
                with conn.transaction():  # savepoint around the migration
                    conn.execute(migration)
                    duration_ms = (time.perf_counter() - start) * 1000
                    locks, table_rows = _locks(conn)
            except psycopg.errors.LockNotAvailable as e:
                raise ShadowError(_lock_hint(e)) from e
            except psycopg.errors.ActiveSqlTransaction as e:
                # e.g. CREATE INDEX CONCURRENTLY: can't run in a transaction, so we can't test it here.
                # Concurrent builds don't block reads or writes, so we report it as safe, with a note.
                note = f"Not testable inside a transaction ({_short(e)}); reported as safe."
                return ShadowResult(Category.SAFE, migration_ok=False, error=_short(e), note=note)
            except psycopg.Error as e:
                duration_ms = (time.perf_counter() - start) * 1000
                msg = _short(e)
                blocked = _blocked_by(e) or [first_target]
                findings = [Finding(b, Category.HARD_BREAK, f"migration refused: {msg}", SOURCE) for b in blocked]
                return ShadowResult(
                    Category.HARD_BREAK, findings, migration_ok=False, error=msg,
                    duration_ms=duration_ms, checked=list(deps),
                    note=f"The migration fails: {msg}",
                )

            after = {name: _run_query(conn, q) for name, q in deps.items()}
            cols_after = {c: _fingerprint(conn, c) for c in altered}

    findings: list[Finding] = []
    for name in deps:
        b, a = before[name], after[name]
        if not b.ok:
            continue  # already failing before the change, nothing to compare
        if not a.ok:
            findings.append(Finding(name, Category.HARD_BREAK, f"fails after the change: {a.error}", SOURCE))
        elif a.digest != b.digest:
            gone = sum((b.digest - a.digest).values())  # rows that no longer appear
            findings.append(Finding(
                name, Category.SILENT_CHANGE,
                f"results differ: {gone} of {b.rows} rows changed or missing, {a.rows} rows after", SOURCE,
            ))

    for col in altered:
        b, a = cols_before[col], cols_after[col]
        if b.ok and a.ok and a.digest != b.digest:
            findings.append(Finding(col, Category.SILENT_CHANGE, f"column values changed ({b.rows} rows)", SOURCE))

    for table, mode in locks.items():
        if mode in BLOCKING_LOCKS and duration_ms >= lock_ms:
            blocks = "reads and writes" if mode == "AccessExclusiveLock" else "writes"
            findings.append(Finding(
                table, Category.LOCK_RISK,
                f"{mode} held for {duration_ms:.0f} ms on ~{table_rows.get(table, 0):,} rows (blocks {blocks})",
                SOURCE,
            ))

    category = max((f.category for f in findings), key=lambda c: c.severity, default=Category.SAFE)
    return ShadowResult(
        category, findings, duration_ms=duration_ms, locks=locks, table_rows=table_rows,
        checked=list(deps),
        note=f"Shadow test: {category.value}, {len(findings)} finding(s), {len(deps)} dependents compared.",
    )
