"""Verify the LLM's safer plan on a disposable shadow copy.

The LLM writes `plan_sql`: the statements of the FIRST, safe phase of its plan. The system (not
the LLM) checks them against a strict allowlist and, if they pass, runs them with
run_shadow_test() on the shadow copy, inside a transaction that is always rolled back. Only a
metadata summary goes back to the LLM.

Allowed statements: ALTER TABLE, CREATE [UNIQUE] INDEX, CREATE [OR REPLACE] VIEW, COMMENT ON.
Everything else (SELECT, INSERT, UPDATE, DELETE, DROP, COPY, BEGIN/COMMIT, DO, ...) is rejected
without running. Statements that mention server-side functions able to read files, open
connections or change settings (pg_*, lo_*, dblink, set_config, ...) are rejected too, even
inside an allowed statement (e.g. a column DEFAULT).

A plan passes when the shadow test of its SQL is `safe`: no error, no view/query result
changes, no long blocking lock.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field

import psycopg

from cia.agent import tools
from cia.models import Category
from cia.shadow import ShadowError, run_shadow_test
from cia.shadow.runner import DEFAULT_LOCK_MS

MAX_STATEMENTS = 10

_ALLOWED = [
    re.compile(r"^ALTER\s+TABLE\s", re.I),
    re.compile(r"^CREATE\s+(?:UNIQUE\s+)?INDEX\s", re.I),
    re.compile(r"^CREATE\s+(?:OR\s+REPLACE\s+)?VIEW\s", re.I),
    re.compile(r"^COMMENT\s+ON\s", re.I),
]
# functions / keywords that can touch the server beyond this database, wherever they appear
_FORBIDDEN = re.compile(
    r"\b(?:pg_\w+|lo_\w+|dblink\w*|set_config|current_setting|copy|execute|"
    r"begin|commit|rollback|savepoint|release|"
    # these run a query given as text, even inside an allowed statement (e.g. a column DEFAULT)
    r"(?:query|table|cursor|schema|database)_to_\w+|\w*_to_xml\w*|xpath\w*|xmlparse|xmltable)\b|\\",
    re.I,
)
_LITERAL = re.compile(r"'(?:[^']|'')*'")


@dataclass
class PlanCheck:
    status: str  # passed | failed | rejected | untestable | error
    lines: list[str] = field(default_factory=list)  # metadata-only summary (sent back to the LLM)

    @property
    def verified(self) -> bool | None:
        """For ImpactReport.plan_verified: True passed, False failed/rejected, None couldn't test."""
        return {"passed": True, "failed": False, "rejected": False}.get(self.status)


def split_sql(sql: str) -> list[str]:
    """Split on ';' outside quotes ('...', "...", $tag$...$tag$) and comments; drop empty parts."""
    parts, cur, i, n = [], [], 0, len(sql)
    while i < n:
        ch = sql[i]
        if ch == "-" and sql.startswith("--", i):  # line comment
            j = sql.find("\n", i)
            i = n if j < 0 else j
            continue
        if ch in "'\"":
            j = i + 1
            while j < n and not (sql[j] == ch and not sql.startswith(ch * 2, j)):
                j += 2 if sql.startswith(ch * 2, j) else 1
            cur.append(sql[i:j + 1])
            i = j + 1
            continue
        if ch == "$" and (m := re.match(r"\$\w*\$", sql[i:])):
            end = sql.find(m.group(0), i + len(m.group(0)))
            j = n if end < 0 else end + len(m.group(0))
            cur.append(sql[i:j])
            i = j
            continue
        if ch == ";":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


def check_statements(statements: list[str]) -> list[str]:
    """Problems that stop the plan from running at all (empty list = allowed)."""
    problems = []
    parts = [p for s in statements for p in split_sql(s)]
    if not parts:
        return ["plan_sql is empty: give the SQL for the first, safe phase of the plan"]
    if len(parts) > MAX_STATEMENTS:
        problems.append(f"too many statements ({len(parts)}, max {MAX_STATEMENTS})")
    if all(re.match(r"^COMMENT\s+ON\s", p, re.I) for p in parts):  # can't fail, so it proves nothing
        problems.append("a plan made only of COMMENT statements changes nothing: give the schema changes "
                        "of the first phase (e.g. ADD COLUMN, CREATE INDEX, ADD CONSTRAINT ... NOT VALID)")
    for p in parts:
        first = " ".join(p.split())[:80]
        if not any(rx.match(p) for rx in _ALLOWED):
            problems.append(f"not allowed (only ALTER TABLE, CREATE INDEX, CREATE VIEW, COMMENT ON): {first}")
        elif m := _FORBIDDEN.search(_LITERAL.sub("''", p)):  # words inside 'quoted text' are fine
            problems.append(f"uses {m.group(0)!r}, which is not allowed in a plan: {first}")
    return problems


def verify_plan(statements: list[str], dbname: str, queries_dir: str | None = "queries",
                lock_ms: float = DEFAULT_LOCK_MS) -> PlanCheck:
    problems = check_statements(statements)
    if problems:
        return PlanCheck("rejected", [f"- {p}" for p in problems])
    sql = ";\n".join(p for s in statements for p in split_sql(s)) + ";"
    try:
        r = run_shadow_test(sql, dbname=dbname, queries_dir=queries_dir, lock_ms=lock_ms)
    except (ShadowError, psycopg.Error) as e:
        return PlanCheck("error", [f"- the test could not run: {tools.scrub(str(e).splitlines()[0] if str(e) else '')}"])
    if not r.migration_ok and r.note.startswith("Not testable"):
        return PlanCheck("untestable", [f"- {tools.scrub(r.note)}"])
    status = "passed" if r.migration_ok and r.category == Category.SAFE else "failed"
    return PlanCheck(status, tools.shadow_facts(r))


Verifier = Callable[[list[str]], PlanCheck]


def make_verifier(dbname: str, queries_dir: str | None, lock_ms: float) -> Verifier:
    return lambda statements: verify_plan(statements, dbname, queries_dir, lock_ms)
