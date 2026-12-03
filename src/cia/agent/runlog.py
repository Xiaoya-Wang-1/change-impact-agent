"""Run logs and per-case results.

    data/runs/<YYYY-MM-DD>/<HHMMSS>_<case>.jsonl   one event per line, appended as it happens
    data/results/<approach>.csv                    one row per case (re-running a case replaces its row)

Never write the API key or request headers here. Prompts are already metadata-only.
"""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime, timezone
from pathlib import Path

RUNS_DIR = Path("data/runs")
RESULTS_DIR = Path("data/results")

# The first 7 are the columns proposed to Cassandra for the scorer; the rest are extra detail.
RESULT_FIELDS = ["case_id", "approach", "status", "category", "risk_score", "n_findings", "duration_ms",
                 "plan_verified", "llm_calls", "error"]


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]", "_", name)[:80] or "case"


class RunLog:
    def __init__(self, case_id: str, root: str | Path = RUNS_DIR):
        now = datetime.now()
        self.path = Path(root) / now.strftime("%Y-%m-%d") / f"{now.strftime('%H%M%S')}_{_safe(case_id)}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def event(self, event: str, /, **fields) -> None:
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "event": event, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")


def save_result(row: dict, root: str | Path = RESULTS_DIR, *, fields=RESULT_FIELDS) -> Path:
    """Insert or replace this case's row in data/results/<approach>.csv."""
    path = Path(root) / f"{_safe(row['approach'])}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    if path.is_file():
        with path.open(newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r.get("case_id") != row["case_id"]]
    rows.append({k: row.get(k, "") for k in fields})
    rows.sort(key=lambda r: r["case_id"])
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)
    return path
