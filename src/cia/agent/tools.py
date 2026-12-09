"""The four fact-finding steps, plus the rules for what may be sent to the LLM.

The pipeline runs these in a fixed order (the LLM never chooses or calls them). Everything
that goes into an LLM prompt passes through `scrub()` / the *_facts() helpers, which keep
only metadata: names, types, categories, row counts, lock modes. Never row values.
"""

from __future__ import annotations

import re

from cia.lineage import LineageGraph, changed_objects
from cia.models import Category
from cia.shadow import ShadowResult
from cia.shadow.runner import DEFAULT_LOCK_MS

PRODUCTION_ROWS = 50_000_000  # "what if this table were production-sized?" for the ML model

# ---------------------------------------------------------------- scrubbing

_SCRUB = [
    # invalid input syntax for type integer: "abc"  -> drop EVERYTHING after the colon: the value
    # can itself contain quotes (e.g. XML), so stopping at the next quote would leak the rest
    (re.compile(r"(invalid input (?:syntax|value) for (?:type )?[\w ]+:).*", re.I | re.S), r"\1 <value>"),
    # malformed array literal: "{...}"
    (re.compile(r"(malformed [\w ]+ literal:).*", re.I | re.S), r"\1 <value>"),
    # value "99999999999" is out of range for type integer
    (re.compile(r"\bvalue .*? (is out of range)", re.I | re.S), r"value <value> \1"),
    # Key (email)=(a@b.com) already exists
    (re.compile(r"(Key \([^)]*\))=\(.*\)", re.S), r"\1=(<value>)"),
    # Failing row contains (1, 'x', ...)
    (re.compile(r"(Failing row contains )\(.*\)", re.I | re.S), r"\1(<values>)"),
    # any single-quoted literal
    (re.compile(r"'(?:[^']|'')*'"), "'<value>'"),
    # a double-quoted "name" longer than any Postgres identifier (63 bytes) is data, not a name
    (re.compile(r'"[^"]{64,}"'), '"<value>"'),
]
MAX_MESSAGE = 300


def scrub(text: str) -> str:
    """Remove literal values from a Postgres message; keeps identifiers, types and keywords.

    Messages go to the LLM, so this errs on the side of removing too much, and caps the length.
    """
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text if len(text) <= MAX_MESSAGE else text[:MAX_MESSAGE] + " …"


def duration_bucket(ms: float, lock_ms: float = DEFAULT_LOCK_MS) -> str:
    """Timing for the prompt, as one side of the lock threshold only.

    Exact milliseconds change every run and would defeat the cache. Finer buckets didn't work
    either: a change that takes ~10 ms flipped between "under 10 ms" and "10-100 ms" from run to
    run, changing the prompt (cache miss, possibly a different answer). The only boundary is the
    lock threshold, the same one that decides lock_risk, so the text changes only when the
    category could change too.
    """
    side = "under" if ms < lock_ms else "over"
    return f"{side} the {lock_ms:g} ms lock threshold"


# ---------------------------------------------------------------- 1. parse_migration


def parse_migration(migration: str) -> list[dict]:
    return [{"target": c.target, "action": c.action} for c in changed_objects(migration)]


# ---------------------------------------------------------------- 2. find_dependents


def find_dependents(graph: LineageGraph, targets: list[str]) -> list[dict]:
    out = []
    for target in targets:
        try:
            impacts = graph.downstream(target)
        except KeyError:
            out.append({"target": target, "known": False, "dependents": []})
            continue
        out.append({
            "target": graph.resolve(target),
            "known": True,
            "dependents": [{"name": i.name, "kind": i.kind, "depth": i.depth} for i in impacts],
            **graph.features(target),
        })
    return out


def table_columns(graph: LineageGraph, targets: list[str]) -> dict[str, list[tuple[str, str]]]:
    """Column names and types of each table the migration changes (metadata only, no rows).

    The LLM needs them to write a safer plan that keeps the original type, e.g. a replacement
    column `numeric(5,2)` rather than a bare `numeric`.
    """
    out: dict[str, list[tuple[str, str]]] = {}
    for target in targets:
        try:
            node = graph.resolve(target)
        except KeyError:
            continue  # a table or column the change creates
        data = graph.g.nodes[node]
        table = data.get("relation", node) if data.get("kind") == "column" else node
        if graph.g.nodes.get(table, {}).get("kind") != "table" or table in out:
            continue
        cols = [c for c in graph.g.successors(table) if graph.g.nodes[c].get("kind") == "column"]
        out[table] = [(c.rsplit(".", 1)[1], graph.g.nodes[c].get("type", "?")) for c in cols]
    return out


MAX_VIEW_SQL = 2000  # per view, characters


def view_definitions(graph: LineageGraph, dependents: list[dict]) -> dict[str, str]:
    """SQL definitions of the views the change reaches (code from pg_get_viewdef, no row data).

    The LLM needs them to write a safer plan that rewrites a view (e.g. a new view without a
    column that is being removed). Only affected views, each capped in length.
    """
    out: dict[str, str] = {}
    for target in dependents:
        for d in target["dependents"]:
            if d["kind"] == "view" and d["name"] not in out:
                sql = (graph.g.nodes[d["name"]].get("sql") or "").strip()
                if sql:
                    out[d["name"]] = sql if len(sql) <= MAX_VIEW_SQL else sql[:MAX_VIEW_SQL] + "\n-- (truncated)"
    return dict(sorted(out.items()))


# ---------------------------------------------------------------- 3. predict_risk (Cassandra)


def _placeholder(table_rows: int | None, note: str) -> dict:
    return {"category": None, "probabilities": {}, "supported": False, "table_rows": table_rows, "note": note}


def predict_risk(migration: str, production_rows: int = PRODUCTION_ROWS, *,
                 dbname: str | None = None, queries_dir: str | None = "queries",
                 graph: LineageGraph | None = None) -> dict:
    """Get advisory predictions at the catalog size and at a hypothetical larger size."""
    try:
        from cia.ml import predict
    except ImportError:
        note = "ML dependencies are unavailable"
        return {"actual": _placeholder(None, note), "production": _placeholder(production_rows, note)}

    out = {}
    for scenario, rows in (("actual", None), ("production", production_rows)):
        try:
            p = dict(predict(migration, table_rows=rows, dbname=dbname, queries_dir=queries_dir, graph=graph))
            p["table_rows"] = rows
            out[scenario] = p
        except Exception as e:  # noqa: BLE001 - the model is advisory; report and carry on
            out[scenario] = _placeholder(rows, f"ML model error: {type(e).__name__}")
    return out


def ml_facts(prediction: dict) -> list[str]:
    lines = []
    for scenario, p in prediction.items():
        size = "at the current table size" if p.get("table_rows") is None else f"at {p['table_rows']:,} rows"
        if not p.get("supported"):
            lines.append(f"- {size}: no prediction ({p.get('note') or 'outside the training data'})")
            continue
        cat = getattr(p.get("category"), "value", p.get("category"))
        conf = max((p.get("probabilities") or {}).values(), default=0.0)
        lines.append(f"- {size}: {cat}, confidence {conf:.2f}")
    return lines


# ---------------------------------------------------------------- 4. shadow test (Sagar)


def shadow_facts(result: ShadowResult) -> list[str]:
    """The shadow test result as prompt lines. Built from structured fields, never raw data."""
    lines = []
    if result.migration_ok:
        lines.append("- migration: succeeded")
    else:
        lines.append(f"- migration: FAILED: {scrub(result.error)}")
    lines.append(f"- duration: {duration_bucket(result.duration_ms)}")
    blocking = result.blocking_locks
    if blocking:
        locks = ", ".join(f"{t} {m} (~{result.table_rows.get(t, 0):,} rows)" for t, m in sorted(blocking.items()))
        lines.append(f"- blocking locks: {locks}")
    else:
        lines.append("- blocking locks: none")
    lines.append(f"- compared {len(result.checked)} views/queries before and after")
    if result.findings:
        lines.append("- findings:")
        # fixed order: Postgres returns locks in no particular order, which reordered these lines
        # between runs (different prompt, cache miss)
        for f in sorted(result.findings, key=lambda f: (-f.category.severity, f.object_name)):
            if f.category == Category.LOCK_RISK:
                mode = result.locks.get(f.object_name, "lock")
                detail = f"{mode} on ~{result.table_rows.get(f.object_name, 0):,} rows held past the lock threshold"
            else:
                detail = scrub(f.evidence)
            lines.append(f"  - {f.object_name}: {f.category.value}, {detail}")
    else:
        lines.append("- findings: none")
    lines.append(f"- overall category: {result.category.value}")
    return lines
