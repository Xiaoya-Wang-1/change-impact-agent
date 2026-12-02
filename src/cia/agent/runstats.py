"""Statistics from the run logs in data/runs/ (used by `cia runs`).

Each run log is a JSONL file of events written by pipeline.analyze(). This module reads them
back into one `Run` per file and summarizes them: status counts, failure reasons, AI calls,
tokens, time, safer-plan results and API requests per day (to watch the free quota).

By default only the latest run of each case counts, and fake-AI runs are left out.
"""

from __future__ import annotations

import json
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from cia.agent.runlog import RUNS_DIR


@dataclass
class Run:
    path: Path
    case: str = ""
    provider: str = ""
    model: str = ""
    started: str = ""  # ISO timestamp (UTC) of run_start
    finished: bool = False  # has a run_end event (False = the run crashed or was stopped)
    status: str = "unfinished"  # ok | failed | incomplete | unfinished
    error_kind: str = ""
    category: str = ""
    risk: float | None = None
    ms: float = 0.0
    api_requests: int = 0  # requests that reached the provider (successes + errors), i.e. quota used
    api_ok: int = 0
    cache_hits: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_errors: Counter = field(default_factory=Counter)  # error kind -> count (including retried ones)
    invalid_outputs: int = 0
    plan_verified: bool | None = None
    plan_statuses: list[str] = field(default_factory=list)  # one per verification attempt
    events: list[dict] = field(default_factory=list)

    @property
    def day(self) -> str:
        """Local date of the run: the data/runs/<YYYY-MM-DD>/ folder it was written to."""
        return self.path.parent.name


def read_run(path: Path) -> Run:
    run = Run(path=path)
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue  # a half-written last line from a crash
        run.events.append(e)
        kind = e.get("event")
        if kind == "run_start":
            run.case, run.provider, run.model = e.get("case", ""), e.get("provider", ""), e.get("model", "")
            run.started = e.get("ts", "")
        elif kind == "llm_call":
            if e.get("cache") == "hit":
                run.cache_hits += 1
            else:
                run.api_requests += 1
                run.api_ok += 1
                run.tokens_in += e.get("tokens_in") or 0
                run.tokens_out += e.get("tokens_out") or 0
        elif kind == "llm_error":
            run.api_requests += 1
            run.llm_errors[e.get("kind", "unknown")] += 1
        elif kind == "invalid_output":
            run.invalid_outputs += 1
        elif kind == "plan_check":
            run.plan_statuses.append(e.get("status", ""))
        elif kind == "merge":
            run.plan_verified = e.get("plan_verified")
        elif kind == "run_end":
            run.finished = True
            run.status = e.get("status", "")
            run.error_kind = e.get("error_kind") or ""
            run.category = e.get("category") or ""
            run.risk = e.get("risk")
            run.ms = e.get("ms") or 0.0
    return run


def load_runs(root: str | Path = RUNS_DIR, day: str | None = None, include_fake: bool = False) -> list[Run]:
    """Every run log under root (optionally one YYYY-MM-DD folder), oldest first."""
    pattern = f"{day}/*.jsonl" if day else "*/*.jsonl"
    runs = [read_run(p) for p in sorted(Path(root).glob(pattern))]
    runs = [r for r in runs if include_fake or r.provider != "fake"]
    return sorted(runs, key=lambda r: (r.started, str(r.path)))


def latest_per_case(runs: list[Run]) -> list[Run]:
    latest: dict[str, Run] = {}
    for r in runs:  # oldest first, so later runs overwrite earlier ones
        latest[r.case] = r
    return sorted(latest.values(), key=lambda r: r.case)


def summarize(runs: list[Run], all_runs: list[Run] | None = None) -> dict:
    """Numbers for the overview. `runs` = the runs being summarized (usually latest per case);
    `all_runs` = every run, for the quota count (re-runs use quota too)."""
    all_runs = all_runs if all_runs is not None else runs
    durations = [r.ms for r in runs if r.finished and r.ms]
    with_plan = [r for r in runs if r.plan_statuses]
    plan = Counter("passed" if r.plan_verified is True else "failed" if r.plan_verified is False else "not tested"
                   for r in with_plan)
    return {
        "runs": len(runs),
        "status": Counter(r.status for r in runs),
        "category": Counter(r.category for r in runs if r.status == "ok"),
        "error_kind": Counter(r.error_kind or r.status for r in runs if r.status != "ok"),
        "llm_errors": sum((r.llm_errors for r in runs), Counter()),
        "invalid_outputs": sum(r.invalid_outputs for r in runs),
        "api_requests": sum(r.api_requests for r in runs),
        "cache_hits": sum(r.cache_hits for r in runs),
        "tokens_in": sum(r.tokens_in for r in runs),
        "tokens_out": sum(r.tokens_out for r in runs),
        "ms_mean": statistics.mean(durations) if durations else 0.0,
        "ms_median": statistics.median(durations) if durations else 0.0,
        "plan": plan,
        "plan_cases": len(with_plan),
        "plan_attempts_mean": statistics.mean(len(r.plan_statuses) for r in with_plan) if with_plan else 0.0,
        "requests_per_day": dict(sorted(Counter(
            r.day for r in all_runs for _ in range(r.api_requests)).items())),
    }


# ---------------------------------------------------------------- text output for `cia runs`


def _counts(counter: Counter, order: list[str] | None = None) -> str:
    keys = order + [k for k in counter if k not in order] if order else sorted(counter)
    return " · ".join(f"{k} {counter[k]}" for k in keys if counter.get(k)) or "none"


def format_overview(runs: list[Run], all_runs: list[Run], expected: dict[str, str] | None = None,
                    root: str | Path = RUNS_DIR, latest_only: bool = True) -> str:
    if not runs:
        return f"No run logs in {root}. Run `cia analyze` first."
    s = summarize(runs, all_runs)
    scope = "the latest run of each case" if latest_only else "every run"
    unit = "case" if latest_only else "run"
    lines = [f"Run logs: {root} · {len(all_runs)} runs, {len({r.case for r in all_runs})} cases "
             f"(counting {scope}; fake-AI runs left out)", ""]
    lines.append(f"Status         {_counts(s['status'], ['ok', 'failed', 'incomplete', 'unfinished'])}")
    lines.append(f"Categories     {_counts(s['category'], ['hard_break', 'silent_change', 'lock_risk', 'safe'])}")
    if expected:
        graded = [r for r in runs if r.case in expected]
        if graded:
            right = sum(r.status == "ok" and r.category == expected[r.case] for r in graded)
            lines.append(f"Expected answer matched: {right} of {len(graded)} {unit}s "
                         "(failed/incomplete count as wrong; a sanity check, not the official score)")
    if s["error_kind"]:
        lines.append(f"Why not ok     {_counts(s['error_kind'])}")
    lines.append("")
    per_case = s["api_requests"] / s["runs"] if s["runs"] else 0
    errors = sum(s["llm_errors"].values())
    lines.append(f"AI calls       {s['api_requests']} API requests ({per_case:.1f} per {unit}) · "
                 f"{s['cache_hits']} cache hits · {errors} errors"
                 + (f" ({_counts(s['llm_errors'])})" if errors else "")
                 + (f" · {s['invalid_outputs']} invalid replies" if s["invalid_outputs"] else ""))
    lines.append(f"Tokens         in {s['tokens_in']:,} · out {s['tokens_out']:,}")
    lines.append(f"Time per {unit:5} mean {s['ms_mean'] / 1000:.1f} s · median {s['ms_median'] / 1000:.1f} s")
    if s["plan_cases"]:
        lines.append(f"Safer plans    {s['plan_cases']} cases checked: "
                     f"{_counts(s['plan'], ['passed', 'failed', 'not tested'])} · "
                     f"{s['plan_attempts_mean']:.1f} attempts on average")
    lines.append("")
    lines.append("API requests per day (all runs, i.e. free quota used):")
    lines += [f"  {day}  {n}" for day, n in s["requests_per_day"].items()] or ["  none"]
    lines += ["", "Details: `cia runs --failed` · one case: `cia runs <case_id>`"]
    return "\n".join(lines)


def _last_message(run: Run) -> str:
    for e in reversed(run.events):
        if e.get("event") in ("llm_error", "tool_error", "plan_revision_failed") and e.get("message"):
            return " ".join(str(e["message"]).split())[:120]
    return ""


def format_failed(runs: list[Run]) -> str:
    bad = [r for r in runs if r.status != "ok"]
    plans = [r for r in runs if r.status == "ok" and r.plan_verified is False]
    if not bad and not plans:
        return "Nothing failed: every case finished ok and no safer plan failed verification."
    lines = []
    if bad:
        lines.append(f"Cases that didn't finish ok ({len(bad)}):")
        for r in bad:
            why = r.error_kind or ("crashed or stopped (no run_end)" if not r.finished else "")
            lines.append(f"  {r.case:16} {r.status:11} {why:16} {_last_message(r)}")
            lines.append(f"  {'':16} log: {r.path}")
    if plans:
        lines += ["", f"Safer plans that failed verification ({len(plans)}):"] if lines else \
                 [f"Safer plans that failed verification ({len(plans)}):"]
        for r in plans:
            lines.append(f"  {r.case:16} attempts: {' → '.join(r.plan_statuses)}   log: {r.path}")
    return "\n".join(lines)


def describe(e: dict) -> str:
    """One line describing a log event (used by `cia runs <case>` and the web UI)."""
    kind = e.get("event")
    if kind == "run_start":
        return f"{e.get('case')} · {e.get('provider')} {e.get('model')}"
    if kind == "tool":
        r = e.get("result")
        if isinstance(r, dict):
            r = ", ".join(f"{k}={v}" for k, v in r.items())
        return f"{e.get('name')}: {r}"
    if kind == "llm_request":
        return f"{len(e.get('messages', []))} message(s) sent (show them with --messages)"
    if kind == "llm_call":
        if e.get("cache") == "hit":
            return "cache hit (no API call)"
        return f"attempt {e.get('attempt')} · tokens in {e.get('tokens_in')} / out {e.get('tokens_out')}"
    if kind == "llm_error":
        retry = f" · retry in {e['retry_in_s']} s" if e.get("retry_in_s") else " · giving up"
        return f"{e.get('kind')} ({e.get('status')}) attempt {e.get('attempt')}{retry}: {str(e.get('message', ''))[:80]}"
    if kind == "invalid_output":
        return f"attempt {e.get('attempt')}: {e.get('problem')}"
    if kind == "plan_check":
        n = len(e.get("plan_sql") or [])
        return f"attempt {e.get('attempt')}: {e.get('status')} ({n} statement(s))"
    if kind == "merge":
        return (f"AI said {e.get('llm_category')} / risk {e.get('llm_risk')} → final {e.get('category')} / "
                f"risk {e.get('risk')} · plan_verified {e.get('plan_verified')}")
    if kind == "run_end":
        return f"{e.get('status')} {e.get('category') or ''} · {e.get('llm_calls')} AI call(s)"
    rest = {k: v for k, v in e.items() if k not in ("ts", "event")}
    return json.dumps(rest, ensure_ascii=False, default=str)[:140]


def format_timeline(run: Run, messages: bool = False) -> str:
    lines = [f"{run.case} · {run.status} · log: {run.path}", "  (times in UTC)", ""]
    for e in run.events:
        ms = f"{e['ms'] / 1000:6.1f}s" if isinstance(e.get("ms"), (int, float)) else " " * 7
        lines.append(f"  {e.get('ts', '')[11:19]}  {ms}  {e.get('event', ''):15} {describe(e)}")
        if messages and e.get("event") == "llm_request":
            for m in e.get("messages", []):
                lines.append(f"      [{m.get('role')}]")
                lines += [f"        {line}" for line in str(m.get("content", "")).splitlines()]
    if not run.finished:
        lines.append("  (no run_end: the run crashed or was stopped)")
    return "\n".join(lines)
