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

PRODUCTION_ROWS = 50_000_000  # "what if this table were production-sized?" for the ML model

# ---------------------------------------------------------------- scrubbing

_SCRUB = [
    # invalid input syntax for type integer: "abc"
    (re.compile(r'(invalid input (?:syntax|value) for (?:type )?[\w ]+: )"[^"]*"', re.I), r"\1<value>"),
    # value "99999999999" is out of range for type integer
    (re.compile(r'\bvalue "[^"]*"', re.I), "value <value>"),
    # Key (email)=(a@b.com) already exists
    (re.compile(r"(Key \([^)]*\))=\((?:[^()]|\([^()]*\))*\)"), r"\1=(<value>)"),
    # Failing row contains (1, 'x', ...)
    (re.compile(r"(Failing row contains )\(.*\)", re.I), r"\1(<values>)"),
    # any single-quoted literal
    (re.compile(r"'(?:[^']|'')*'"), "'<value>'"),
]


def scrub(text: str) -> str:
    """Remove literal values from a Postgres message; keeps identifiers, types and keywords."""
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text


def duration_bucket(ms: float) -> str:
    """Coarse timing for the prompt: exact milliseconds change every run and would defeat the cache."""
    for limit, label in ((10, "under 10 ms"), (100, "10-100 ms"), (1000, "100 ms - 1 s"), (10_000, "1-10 s")):
        if ms < limit:
            return label
    return "over 10 s"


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


# ---------------------------------------------------------------- 3. predict_risk (Cassandra)


def _placeholder(table_rows: int | None, note: str) -> dict:
    return {"category": None, "probabilities": {}, "supported": False, "table_rows": table_rows, "note": note}


def predict_risk(migration: str, production_rows: int = PRODUCTION_ROWS) -> dict:
    """ML prediction at the real table size and at production size. Reference only, never a fact.

    Uses cia.ml.predict() once Cassandra's model exists; until then a placeholder with the same
    shape (supported=False). An error in the model never stops the analysis.
    """
    try:
        from cia.ml import predict  # type: ignore[attr-defined]
    except ImportError:
        note = "ML model not available yet (placeholder)"
        return {"actual": _placeholder(None, note), "production": _placeholder(production_rows, note)}

    out = {}
    for scenario, rows in (("actual", None), ("production", production_rows)):
        try:
            p = dict(predict(migration, table_rows=rows))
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
        for f in result.findings:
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
