"""Collect one result per comparison method and held-out migration."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import psycopg

from cia.agent.cache import LLMCache
from cia.agent.llm import LLMError, from_env
from cia.agent.pipeline import LLMCaller, analyze
from cia.agent.runlog import RESULT_FIELDS, RunLog, save_result
from cia.agent.tools import scrub
from cia.baselines import APPROACHES, chatbot, lineage_only, rules_only
from cia.db import connect
from cia.lineage import LineageGraph
from cia.lineage.sources import load_catalog, load_queries
from cia.ml import MODEL_PATH, held_out_migrations, holdout_digest, predict
from cia.models import Category, ImpactReport, load_testset
from cia.report import render_markdown
from cia.shadow import ShadowError, shadow_db
from cia.shadow.runner import DEFAULT_LOCK_MS

LLM_APPROACHES = {"chatbot", "full_agent"}
FIELDS = [*RESULT_FIELDS, "p_safe"]


def result_row(report: ImpactReport) -> dict:
    return {
        "case_id": report.change_id, "approach": report.approach, "status": "ok",
        "category": report.category.value, "risk_score": report.risk_score,
        "n_findings": len(report.affected), "llm_calls": 0,
    }


def completed_cases(out: Path, approach: str) -> set[str]:
    path = out / f"{approach}.csv"
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {r["case_id"] for r in csv.DictReader(stream) if r["status"] in {"ok", "unsupported"}}


def preparation(args, cases, dbname: str) -> dict:
    with connect(dbname) as conn:
        version, bigtable = conn.execute(
            "SELECT current_setting('server_version'), to_regclass('public.rental_big') IS NOT NULL"
        ).fetchone()
        big_rows = conn.execute("SELECT count(*) FROM public.rental_big").fetchone()[0] if bigtable else None

    digest = None
    if MODEL_PATH.is_file():
        digest = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()
        if {"ml_only", "full_agent"}.intersection(args.approaches):
            manifest = json.loads(MODEL_PATH.with_suffix(".json").read_text(encoding="utf-8"))
            if manifest["held_out_sql_sha256"] != holdout_digest(held_out_migrations(cases)):
                raise ValueError("Model holdout differs from this test set. Retrain with cia train --testset.")
    elif {"ml_only", "full_agent"}.intersection(args.approaches):
        raise ValueError("Train the risk model first with cia train.")

    return {
        "testset_sha256": hashlib.sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest(),
        "case_ids": [case.id for case in cases],
        "model_sha256": digest,
        "database": dbname,
        "postgres_version": version,
        "rental_big_rows": big_rows,
        "lock_threshold_ms": args.lock_ms,
        "llm_provider": os.getenv("LLM_PROVIDER", "gemini"),
        "llm_model": os.getenv("LLM_MODEL", ""),
    }


def run(args) -> int:
    cases = load_testset(args.testset)
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Use a nonempty test set with unique case IDs.")
    if unverified := [c.id for c in cases if not c.verified]:
        raise ValueError(f"Verify these cases before scoring: {', '.join(unverified)}")
    databases = {c.database for c in cases}
    if len(databases) != 1:
        raise ValueError("Run each database's test set separately.")
    dbname = databases.pop()
    selected = [c for c in cases if not args.case or c.id in args.case]
    if set(args.case or []).difference(c.id for c in selected):
        raise ValueError("Unknown case ID in --case.")

    spec = preparation(args, cases, dbname)
    if dbname == "pagila" and any("rental_big" in c.migration.lower() for c in selected) and not spec["rental_big_rows"]:
        raise ValueError("Run make bigtable before testing rental_big migrations.")
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.out / "run.json"
    if manifest.is_file():
        if not args.resume:
            raise ValueError("Output directory already contains a run. Use --resume or a new --out.")
        if json.loads(manifest.read_text(encoding="utf-8")) != spec:
            raise ValueError("The test set, model or run settings changed. Select a new --out.")
    else:
        if any(args.out.glob("*.csv")):
            raise ValueError("Output directory contains CSV files without a run manifest.")
        manifest.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")

    completed = {name: completed_cases(args.out, name) for name in args.approaches}
    todo = [(case, name) for case in selected for name in args.approaches if case.id not in completed[name]]
    if not todo:
        print("All selected cases already have results.")
        return 0

    llm = None
    key_error = ""
    remaining = {name for _, name in todo}
    if remaining & LLM_APPROACHES:
        try:
            llm = from_env()
        except LLMError as error:
            key_error = scrub(str(error))

    with connect(dbname) as conn:
        schema, views = load_catalog(conn)
    graph = LineageGraph.build(schema, views, load_queries())
    # Keep one clean copy for the batch. Each test and plan rolls back its changes.
    needs_shadow = "rules_only" in remaining or ("full_agent" in remaining and llm is not None)
    cache = LLMCache(args.out / "llm_cache")
    quota_hit = False
    had_failure = False
    with shadow_db(dbname) if needs_shadow else nullcontext(None) as shadow:
        for case, name in todo:
            started = time.perf_counter()
            row = {"case_id": case.id, "approach": name}
            caller = None
            try:
                if name in LLM_APPROACHES and llm is None:
                    row.update(status="incomplete", error=key_error)
                elif name == "full_agent":
                    result = analyze(case.migration, case.id, llm, dbname=dbname, shadow_dbname=shadow,
                                     lock_ms=args.lock_ms, cache=cache, results_dir=None,
                                     runs_dir=args.out / "logs" / name, skip_llm=quota_hit)
                    quota_hit |= result.error_kind == "quota_exhausted"
                    row.update(result.result_row())
                    if result.report and result.graph:
                        report_dir = args.out / "reports"
                        report_dir.mkdir(exist_ok=True)
                        header = f"> Status: {result.status}\n\n" if result.status != "ok" else ""
                        (report_dir / f"{case.id}.md").write_text(
                            header + render_markdown(result.report, result.graph, result.targets), encoding="utf-8",
                        )
                elif name == "chatbot":
                    log = RunLog(case.id, args.out / "logs" / name)
                    caller = LLMCaller(llm, cache, log, quota_hit, time.sleep)
                    row.update(result_row(chatbot.run(case, schema, caller, log)), llm_calls=caller.calls)
                elif name == "lineage_only":
                    row.update(result_row(lineage_only.run(case, graph)))
                elif name == "rules_only":
                    row.update(result_row(rules_only.run(case, shadow, args.lock_ms)))
                elif name == "ml_only":
                    prediction = predict(case.migration, dbname=dbname, graph=graph)
                    if prediction["supported"]:
                        category = prediction["category"]
                        probability = prediction["probabilities"][Category.SAFE]
                        report = ImpactReport(case.id, "ml_only", category, risk_score=(1 - probability) * 100)
                        row.update(result_row(report), p_safe=probability)
                    else:
                        row.update(status="unsupported", error=prediction["note"])
            except LLMError as error:
                quota_hit |= error.kind == "quota_exhausted"
                status = "incomplete" if error.kind == "quota_exhausted" else "failed"
                row.update(status=status, error=f"{error.kind}: {scrub(str(error))}",
                           llm_calls=caller.calls if caller else 0)
            except (ShadowError, psycopg.Error) as error:
                row.update(status="failed", error=scrub(str(error)))
            row.setdefault("duration_ms", round((time.perf_counter() - started) * 1000, 1))
            save_result(row, args.out, fields=FIELDS)
            had_failure |= row["status"] in {"failed", "incomplete"}
            print(f"{case.id:16} {name:13} {row['status']:12} {row.get('category', '')}", flush=True)
    return int(had_failure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testset", default="eval/testset")
    parser.add_argument("--out", default=Path("data/results/evaluation"), type=Path)
    parser.add_argument("--approach", dest="approaches", action="append", choices=APPROACHES)
    parser.add_argument("--case", action="append", help="Run one case ID (repeatable for smoke runs)")
    parser.add_argument("--lock-ms", type=float, default=DEFAULT_LOCK_MS)
    parser.add_argument("--resume", action="store_true", help="Reuse successful results in the same run directory")
    args = parser.parse_args()
    args.approaches = tuple(dict.fromkeys(args.approaches or APPROACHES))
    if args.lock_ms <= 0:
        parser.error("--lock-ms must be greater than zero")
    try:
        return run(args)
    except (ValueError, OSError, ShadowError, psycopg.Error) as error:
        print(f"Evaluation failed: {scrub(str(error))}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
