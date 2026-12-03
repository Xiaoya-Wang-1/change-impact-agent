"""Score the held-out comparison from saved CSVs. No database or API calls."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from cia.baselines import APPROACHES
from cia.models import Category, TestCase, load_testset

TRIAGE_THRESHOLD = 0.90
LABELS = [label.value for label in Category]


def read_results(root: Path, approach: str, case_ids: set[str]) -> dict[str, dict]:
    path = root / f"{approach}.csv"
    if not path.is_file():
        return {}
    records = {}
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        if not {"case_id", "approach", "status", "category"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing result columns in {path}.")
        for row in reader:
            case_id = row["case_id"]
            if case_id not in case_ids or case_id in records or row["approach"] != approach:
                raise ValueError(f"Unknown, duplicate or mismatched case {case_id!r} in {path}.")
            if row["status"] not in {"ok", "failed", "incomplete", "unsupported"}:
                raise ValueError(f"Unknown status for {case_id!r} in {path}.")
            if row["status"] == "ok" and row["category"] not in LABELS:
                raise ValueError(f"Unknown category for {case_id!r} in {path}.")
            records[case_id] = row
    return records


def ratio(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def score_approach(cases: list[TestCase], approach: str, records: dict[str, dict]) -> tuple[dict, list, list]:
    details = []
    for case in cases:
        row = records.get(case.id, {})
        status = row.get("status", "missing")
        predicted = row["category"] if status == "ok" else ""
        details.append({
            "case_id": case.id, "approach": approach, "expected": case.category.value,
            "predicted": predicted, "status": status, "correct": predicted == case.category,
            "duration_ms": row.get("duration_ms", ""), "plan_verified": row.get("plan_verified", ""),
            "p_safe": row.get("p_safe", ""), "llm_calls": row.get("llm_calls", ""), "error": row.get("error", ""),
        })

    status_counts = Counter(d["status"] for d in details)
    risks = [d for d in details if d["expected"] != "safe"]
    safe = [d for d in details if d["expected"] == "safe"]
    hits = sum(bool(d["predicted"]) and d["predicted"] != "safe" for d in risks)
    alarms = sum(bool(d["predicted"]) and d["predicted"] != "safe" for d in safe)
    safe_correct = sum(d["correct"] for d in safe)
    correct = sum(d["correct"] for d in details)

    plans = [d for d in details if d["status"] == "ok" and d["plan_verified"].lower() in {"true", "false"}]
    passed = sum(d["plan_verified"].lower() == "true" for d in plans)
    summary = {
        "approach": approach, "cases": len(cases), "completed": status_counts["ok"],
        "failed": status_counts["failed"], "incomplete": status_counts["incomplete"],
        "unsupported": status_counts["unsupported"], "missing": status_counts["missing"],
        "risk_cases": len(risks), "risks_detected": hits, "risk_detection_rate": ratio(hits, len(risks)),
        "safe_cases": len(safe), "false_alarms": alarms, "false_alarm_rate": ratio(alarms, len(safe)),
        "safe_correct": safe_correct, "safe_unclassified": len(safe) - safe_correct - alarms,
        "category_correct": correct, "category_accuracy": ratio(correct, len(cases)),
        "plans_checked": len(plans) if approach == "full_agent" else None,
        "plans_passed": passed if approach == "full_agent" else None,
        "plan_pass_rate": ratio(passed, len(plans)) if approach == "full_agent" else None,
        "plan_coverage_on_risks": (
            ratio(sum(d["expected"] != "safe" for d in plans), len(risks)) if approach == "full_agent" else None
        ),
    }
    by_label = []
    for label in LABELS:
        relevant = [d for d in details if d["expected"] == label]
        counts = Counter(d["predicted"] or "unclassified" for d in relevant)
        by_label.append({
            "approach": approach, "expected": label, "total": len(relevant),
            **{predicted: counts[predicted] for predicted in (*LABELS, "unclassified")},
            "recall": ratio(counts[label], len(relevant)),
        })
    return summary, details, by_label


def triage(cases: list[TestCase], ml: dict[str, dict], rules: dict[str, dict]) -> dict:
    shadow_ms = {}
    for case_id, row in rules.items():
        if row["status"] == "ok" and row.get("duration_ms"):
            shadow_ms[case_id] = float(row["duration_ms"])

    skipped, missed = [], []
    for case in cases:
        row = ml.get(case.id, {})
        score = row.get("p_safe")
        if (case.id in shadow_ms and row.get("status") == "ok" and row.get("category") == "safe"
                and score not in (None, "") and float(score) >= TRIAGE_THRESHOLD):
            skipped.append(case.id)
            if case.category != Category.SAFE:
                missed.append(case.id)

    total = sum(shadow_ms.values())
    saved = sum(shadow_ms[case_id] for case_id in skipped)
    return {
        "safe_threshold": TRIAGE_THRESHOLD, "cases": len(cases), "cases_with_shadow_time": len(shadow_ms),
        "would_skip": len(skipped), "risks_missed": len(missed), "missed_case_ids": " ".join(missed),
        "shadow_ms_total": round(total, 1), "shadow_ms_saved": round(saved, 1),
        "shadow_time_saved_fraction": round(saved / total, 4) if total else None,
    }


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--testset", default="eval/testset")
    parser.add_argument("--results", type=Path, default=Path("data/results/evaluation"))
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    try:
        cases = load_testset(args.testset)
        ids = {case.id for case in cases}
        if not cases or len(ids) != len(cases) or not all(case.verified for case in cases):
            raise ValueError("Use a verified, nonempty test set with unique case IDs.")
        if not any((args.results / f"{name}.csv").is_file() for name in APPROACHES):
            raise ValueError(f"No evaluation CSVs in {args.results}.")
        manifest = args.results / "run.json"
        if manifest.is_file():
            digest = hashlib.sha256(json.dumps([asdict(c) for c in cases], sort_keys=True).encode()).hexdigest()
            if json.loads(manifest.read_text(encoding="utf-8"))["testset_sha256"] != digest:
                raise ValueError("Saved results were collected on a different test set.")
        rows = {name: read_results(args.results, name, ids) for name in APPROACHES}
        summaries, details, categories = [], [], []
        for name in APPROACHES:
            summary, by_case, by_category = score_approach(cases, name, rows[name])
            summaries.append(summary)
            details.extend(by_case)
            categories.extend(by_category)
        write_csv(args.out / "results.csv", summaries)
        write_csv(args.out / "case_results.csv", details)
        write_csv(args.out / "category_results.csv", categories)
        write_csv(args.out / "triage.csv", [triage(cases, rows["ml_only"], rows["rules_only"])])
    except (OSError, ValueError) as error:
        parser.exit(1, f"Scoring failed: {error}\n")
    for summary in summaries:
        print(f"{summary['approach']:13} {summary['category_correct']:2}/{len(cases)} correct, "
              f"{summary['completed']:2} completed")
    print(f"wrote {args.out / 'results.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
