"""`cia runs`: reading run logs back and summarizing them (no database, no API)."""

import json
from pathlib import Path

from cia.agent import pipeline, runstats
from cia.agent.cache import LLMCache
from cia.agent.llm import FakeLLM
from cia.agent.runlog import RunLog
from cia.cli import main
from test_agent import GOOD, _facts


def _write(root: Path, day: str, name: str, events: list[dict]) -> Path:
    path = root / day / f"{name}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e) + "\n" for e in events))
    return path


def _ok_run(root, day, name, case, ts, plan=None, api=1, provider="gemini"):
    events = [{"ts": ts, "event": "run_start", "case": case, "provider": provider, "model": "m"},
              {"ts": ts, "event": "llm_call", "cache": "miss", "attempt": 1, "ms": 900, "tokens_in": 100,
               "tokens_out": 20}] * api
    events = events[:1] + [e for e in events if e["event"] == "llm_call"]
    for status in plan or []:
        events.append({"ts": ts, "event": "plan_check", "attempt": 1, "status": status, "plan_sql": ["x"]})
    events += [{"ts": ts, "event": "merge", "plan_verified": (plan[-1] == "passed") if plan else None},
               {"ts": ts, "event": "run_end", "status": "ok", "category": "silent_change", "risk": 70,
                "llm_calls": api, "ms": 2000}]
    return _write(root, day, name, events)


def test_read_run_counts_quota_and_plan(tmp_path):
    p = _write(tmp_path, "2026-12-02", "a", [
        {"ts": "2026-12-02T10:00:00", "event": "run_start", "case": "c1", "provider": "gemini", "model": "m"},
        {"ts": "t", "event": "llm_error", "kind": "server", "status": 503, "attempt": 1, "message": "busy"},
        {"ts": "t", "event": "llm_call", "cache": "miss", "attempt": 2, "tokens_in": 500, "tokens_out": 80},
        {"ts": "t", "event": "llm_call", "cache": "hit"},
        {"ts": "t", "event": "plan_check", "attempt": 1, "status": "failed"},
        {"ts": "t", "event": "plan_check", "attempt": 2, "status": "passed"},
        {"ts": "t", "event": "merge", "plan_verified": True},
        {"ts": "t", "event": "run_end", "status": "ok", "category": "hard_break", "risk": 100, "ms": 5000},
    ])
    r = runstats.read_run(p)
    assert (r.case, r.status, r.category, r.finished) == ("c1", "ok", "hard_break", True)
    assert r.api_requests == 2 and r.api_ok == 1 and r.cache_hits == 1  # the 503 used quota too
    assert (r.tokens_in, r.tokens_out) == (500, 80)
    assert r.llm_errors == {"server": 1}
    assert r.plan_statuses == ["failed", "passed"] and r.plan_verified is True
    assert r.day == "2026-12-02"


def test_crashed_run_and_broken_last_line(tmp_path):
    p = _write(tmp_path, "2026-12-02", "a", [
        {"ts": "t", "event": "run_start", "case": "c1", "provider": "gemini", "model": "m"}])
    with p.open("a") as f:
        f.write('{"ts": "t", "event": "tool", "na')  # half-written line from a crash
    r = runstats.read_run(p)
    assert r.status == "unfinished" and not r.finished


def test_latest_per_case_and_fake_runs_left_out(tmp_path):
    _ok_run(tmp_path, "2026-12-01", "old", "c1", "2026-12-01T10:00:00")
    new = _ok_run(tmp_path, "2026-12-02", "new", "c1", "2026-12-02T10:00:00")
    _ok_run(tmp_path, "2026-12-02", "fake", "c2", "2026-12-02T11:00:00", provider="fake")
    every = runstats.load_runs(tmp_path)
    assert len(every) == 2  # fake left out
    assert len(runstats.load_runs(tmp_path, include_fake=True)) == 3
    assert [r.path for r in runstats.latest_per_case(every)] == [new]
    assert len(runstats.load_runs(tmp_path, day="2026-12-01")) == 1


def test_summary_counts_quota_over_all_runs(tmp_path):
    _ok_run(tmp_path, "2026-12-01", "a", "c1", "2026-12-01T10:00:00", api=2)
    _ok_run(tmp_path, "2026-12-02", "b", "c1", "2026-12-02T10:00:00", plan=["failed", "passed"])
    _ok_run(tmp_path, "2026-12-02", "c", "c2", "2026-12-02T11:00:00", plan=["failed", "failed", "failed"])
    every = runstats.load_runs(tmp_path)
    s = runstats.summarize(runstats.latest_per_case(every), every)
    assert s["runs"] == 2 and s["api_requests"] == 2  # latest runs only
    assert s["requests_per_day"] == {"2026-12-01": 2, "2026-12-02": 2}  # quota: every run
    assert s["plan"] == {"passed": 1, "failed": 1} and s["plan_attempts_mean"] == 2.5


def test_overview_and_failed_text(tmp_path):
    _ok_run(tmp_path, "2026-12-02", "a", "c1", "2026-12-02T10:00:00", plan=["passed"])
    _ok_run(tmp_path, "2026-12-02", "b", "c2", "2026-12-02T11:00:00", plan=["failed", "rejected", "failed"])
    _write(tmp_path, "2026-12-02", "c", [
        {"ts": "2026-12-02T12:00:00", "event": "run_start", "case": "c3", "provider": "gemini", "model": "m"},
        {"ts": "t", "event": "llm_error", "kind": "quota_exhausted", "status": 429, "attempt": 1,
         "message": "Quota exceeded per day"},
        {"ts": "t", "event": "run_end", "status": "incomplete", "error_kind": "quota_exhausted", "ms": 100}])
    every = runstats.load_runs(tmp_path)
    runs = runstats.latest_per_case(every)

    text = runstats.format_overview(runs, every, {"c1": "silent_change", "c2": "hard_break", "c3": "safe"},
                                    root=tmp_path)
    assert "ok 2 · incomplete 1" in text
    assert "Expected answer matched: 1 of 3 cases" in text  # c2 wrong category, c3 incomplete = wrong
    assert "Why not ok     quota_exhausted 1" in text
    assert "passed 1 · failed 1" in text

    failed = runstats.format_failed(runs)
    assert "c3" in failed and "Quota exceeded per day" in failed
    assert "c2               attempts: failed → rejected → failed" in failed
    assert runstats.format_failed([r for r in runs if r.case == "c1"]).startswith("Nothing failed")
    assert "No run logs" in runstats.format_overview([], [], root=tmp_path)


def test_log_written_by_the_pipeline_is_read_correctly(tmp_path):
    """Keeps runstats in sync with the event names the pipeline actually writes."""
    log = RunLog("pagila-ex-002", tmp_path)
    log.event("run_start", case="pagila-ex-002", provider="fake", model="fake-model")
    r = pipeline.analyze_facts(_facts(), "pagila-ex-002", FakeLLM(GOOD), LLMCache(tmp_path / "cache"), log,
                               sleep=lambda s: None)
    log.event("run_end", status=r.status, category=r.report.category.value, risk=r.report.risk_score,
              llm_calls=r.llm_calls, ms=10)
    run = runstats.read_run(log.path)
    assert run.status == "ok" and run.category == "silent_change"
    assert run.api_requests == 1 and run.tokens_in > 0
    timeline = runstats.format_timeline(run, messages=True)
    assert "llm_request" in timeline and "[system]" in timeline and "merge" in timeline


def test_cli(tmp_path, capsys):
    _ok_run(tmp_path, "2026-12-02", "a", "c1", "2026-12-02T10:00:00")
    assert main(["runs", "--dir", str(tmp_path), "--testset", str(tmp_path / "none")]) == 0
    assert "Status         ok 1" in capsys.readouterr().out
    assert main(["runs", "c1", "--dir", str(tmp_path)]) == 0
    assert "run_end" in capsys.readouterr().out
    assert main(["runs", "nope", "--dir", str(tmp_path)]) == 1
