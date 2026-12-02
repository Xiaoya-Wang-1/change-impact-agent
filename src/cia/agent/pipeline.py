"""The agent: a fixed pipeline of fact-finding tools, then one LLM call that reasons about the facts.

    parse_migration -> find_dependents -> predict_risk (ML) -> run_shadow_test (shadow copy, rolled back)
        -> LLM: explanation, risk score within the allowed range, safer plan (JSON)
        -> merge (facts first) -> ImpactReport

Rules (see agent-design.zh.md):
- The code runs every tool, in this order, every time. The LLM can't skip the shadow test or
  run anything: it only receives metadata as text and returns text.
- Facts first: the category is always the shadow test's. For silent_change the LLM may set the
  risk score within 40-90 (how bad the change is); every other category has a fixed score.
- A tool failure (database down, lock timeout) fails the case. We never let the LLM guess.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import psycopg

from cia.agent import tools
from cia.agent.cache import LLMCache
from cia.agent.llm import LLMClient, LLMError, LLMReply, Message
from cia.agent.runlog import RESULTS_DIR, RUNS_DIR, RunLog, save_result
from cia.db import connect
from cia.lineage import LineageGraph
from cia.models import Category, Finding, ImpactReport
from cia.shadow import ShadowError, ShadowResult, run_shadow_test, shadow_db
from cia.shadow.runner import DEFAULT_LOCK_MS

APPROACH = "full_agent"
MAX_ATTEMPTS = 3  # per LLM call, for retryable errors (rate limit, 5xx, network)
MAX_INVALID = 1  # extra tries when the reply isn't valid JSON
SILENT_RISK_RANGE = (40, 90)
FIXED_RISK = {Category.SAFE: 0.0, Category.LOCK_RISK: 50.0, Category.HARD_BREAK: 100.0}
DEFAULT_SILENT_RISK = 70.0

SYSTEM_PROMPT = """You review database migrations before they go live.

Rules:
1. The shadow test results are facts from a real test on a disposable copy. Never contradict them.
2. The model prediction is a guess from a machine learning model, not a fact.
3. You never see row data, only metadata (names, types, counts, categories).
4. The final category is the shadow test's category. Repeat it, don't change it.
5. risk_score: an integer. For silent_change choose 40-90 by how harmful the change is
   (e.g. rounding money is worse than a column that no report uses). For other categories use
   safe=0, lock_risk=50, hard_break=100.
6. If the model prediction disagrees with the shadow test, explain why in disagreement_note
   (e.g. our test tables are small, so a lock that is short here can be long in production).
   Otherwise leave it empty.

Reply with only a JSON object:
{"category": "<shadow test category>",
 "risk_score": <integer 0-100>,
 "explanation": "<2-5 sentences for an engineer: what breaks or changes, and why>",
 "safer_plan": "<numbered steps for a safer way to make this change; SQL in backticks; empty if already safe>",
 "disagreement_note": "<empty, or why the model prediction and the test disagree>"}"""


# ---------------------------------------------------------------- results


@dataclass
class Facts:
    migration: str
    changes: list[dict]
    dependents: list[dict]
    ml: dict
    shadow: ShadowResult


@dataclass
class AnalysisResult:
    case_id: str
    status: str  # ok | failed | incomplete
    report: ImpactReport | None = None
    targets: list[str] = field(default_factory=list)
    error: str = ""
    error_kind: str = ""
    llm_calls: int = 0  # real API calls (cache hits not counted)
    duration_ms: float = 0.0
    log_path: Path | None = None
    graph: LineageGraph | None = None  # for render_markdown()
    prompt: str = ""  # the facts message sent to the LLM (metadata only), for transparency

    def result_row(self) -> dict:
        r = self.report
        return {
            "case_id": self.case_id, "approach": r.approach if r else APPROACH, "status": self.status,
            "category": r.category.value if r and self.status == "ok" else "",
            "risk_score": r.risk_score if r and self.status == "ok" else "",
            "n_findings": len(r.affected) if r and self.status == "ok" else "",
            "duration_ms": round(self.duration_ms), "plan_verified": "" if not r or r.plan_verified is None
            else r.plan_verified, "llm_calls": self.llm_calls, "error": self.error[:200],
        }


# ---------------------------------------------------------------- facts


def gather_facts(migration: str, graph: LineageGraph, shadow_dbname: str, queries_dir: str | None,
                 lock_ms: float, log: RunLog) -> Facts:
    """Steps 1-4. Raises ShadowError / psycopg.Error if the shadow test can't run."""
    t = time.perf_counter()
    changes = tools.parse_migration(migration)
    log.event("tool", name="parse_migration", ms=_ms(t), result=changes)

    t = time.perf_counter()
    dependents = tools.find_dependents(graph, [c["target"] for c in changes])
    log.event("tool", name="find_dependents", ms=_ms(t),
              result=[{"target": d["target"], "n": len(d["dependents"])} for d in dependents])

    t = time.perf_counter()
    ml = tools.predict_risk(migration)
    log.event("tool", name="predict_risk", ms=_ms(t),
              result={k: v.get("category") if v.get("supported") else "unsupported" for k, v in ml.items()})

    t = time.perf_counter()
    shadow = run_shadow_test(migration, dbname=shadow_dbname, queries_dir=queries_dir, lock_ms=lock_ms)
    log.event("tool", name="run_shadow_test", ms=_ms(t), result={
        "category": shadow.category.value, "migration_ok": shadow.migration_ok,
        "n_findings": len(shadow.findings), "checked": len(shadow.checked)})
    return Facts(migration, changes, dependents, ml, shadow)


def facts_prompt(f: Facts) -> str:
    """The user message: every fact as plain text. Metadata only; see tools.scrub()."""
    lines = ["Migration:", f.migration.strip(), "", "Changed objects:"]
    lines += [f"- {c['target']} ({c['action']})" for c in f.changes] or ["- none recognised"]
    lines += ["", "Dependents (from the dependency map):"]
    deps = [d for t in f.dependents for d in t["dependents"]]
    lines += [f"- {d['name']} ({d['kind']}, depth {d['depth']})" for d in deps] or ["- none found"]
    lines += ["", "Shadow test (real test results, on a disposable copy, rolled back):"]
    lines += tools.shadow_facts(f.shadow)
    lines += ["", "Model prediction (not a test result):"]
    lines += tools.ml_facts(f.ml)
    return "\n".join(lines)


# ---------------------------------------------------------------- LLM


def _ms(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 1)


def parse_reply(text: str) -> tuple[dict | None, str]:
    """Validate the LLM's JSON. Returns (data, "") or (None, reason)."""
    body = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        data = json.loads(body)
    except json.JSONDecodeError as e:
        return None, f"not valid JSON ({e.msg})"
    if not isinstance(data, dict):
        return None, "the reply must be a JSON object"
    risk = data.get("risk_score")
    if isinstance(risk, bool) or not isinstance(risk, (int, float)) or not 0 <= risk <= 100:
        return None, "risk_score must be a number from 0 to 100"
    if not isinstance(data.get("explanation"), str) or not data["explanation"].strip():
        return None, "explanation must be a non-empty string"
    for key in ("safer_plan", "disagreement_note", "category"):
        if key in data and data[key] is not None and not isinstance(data[key], str):
            return None, f"{key} must be a string"
    return data, ""


class _Caller:
    """One LLM call with cache, retries and logging. Counts real API calls."""

    def __init__(self, llm: LLMClient, cache: LLMCache, log: RunLog, skip_llm: bool,
                 sleep: Callable[[float], None]):
        self.llm, self.cache, self.log, self.skip_llm, self.sleep = llm, cache, log, skip_llm, sleep
        self.calls = 0

    def __call__(self, messages: list[Message]) -> LLMReply:
        cached = self.cache.get(self.llm.provider, self.llm.model, messages)
        if cached:
            self.log.event("llm_call", cache="hit", model=self.llm.model)
            return cached
        if self.skip_llm:
            raise LLMError("quota_exhausted", "skipped: the daily quota ran out earlier in this run")
        key = self.cache.key(self.llm.provider, self.llm.model, messages, True)
        self.log.event("llm_request", provider=self.llm.provider, model=self.llm.model, key=key, messages=messages)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            t = time.perf_counter()
            self.calls += 1
            try:
                reply = self.llm.chat(messages, json_mode=True)
            except LLMError as e:
                last = attempt == MAX_ATTEMPTS or not e.retryable
                wait = None if last else min(e.retry_after or 2.0 ** attempt, 60.0)
                self.log.event("llm_error", kind=e.kind, status=e.status, attempt=attempt, ms=_ms(t),
                               message=str(e)[:300], retry_in_s=wait)
                if last:
                    raise
                self.sleep(wait)
                continue
            self.log.event("llm_call", cache="miss", attempt=attempt, ms=_ms(t), served_by=reply.model,
                           tokens_in=reply.input_tokens, tokens_out=reply.output_tokens)
            return reply
        raise AssertionError("unreachable")


def ask_llm(facts: Facts, caller: _Caller, log: RunLog) -> dict:
    """Send the facts, validate the JSON, retry once if it's invalid. Raises LLMError."""
    messages: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": facts_prompt(facts)}]
    for tries in range(MAX_INVALID + 1):
        reply = caller(messages)
        data, problem = parse_reply(reply.text)
        if data is not None:
            if not reply.cached:  # only replies that passed validation are cached
                caller.cache.put(caller.llm.provider, caller.llm.model, messages, reply)
            return data
        log.event("invalid_output", attempt=tries + 1, problem=problem, cached=reply.cached)
        messages = messages + [
            {"role": "assistant", "content": reply.text},
            {"role": "user", "content": f"Your reply was not valid: {problem}. "
                                        "Reply again with only the JSON object described in the instructions."},
        ]
    raise LLMError("invalid_output", f"reply still invalid after {MAX_INVALID + 1} tries: {problem}")


# ---------------------------------------------------------------- merge + report


def merge_risk(category: Category, llm_risk: float | None) -> float:
    """Facts first: only silent_change takes the LLM's score, clamped to 40-90."""
    if category != Category.SILENT_CHANGE:
        return FIXED_RISK[category]
    if llm_risk is None:
        return DEFAULT_SILENT_RISK
    lo, hi = SILENT_RISK_RANGE
    return float(min(max(round(llm_risk), lo), hi))


def _one_step_per_line(plan: str) -> str:
    """'1. a 2. b' -> '1. a\\n2. b' (models often put a numbered list on one line)."""
    return re.sub(r"(?<=\S)[ \t]+(?=\d{1,2}\.\s+\S)", "\n", plan)


def build_report(facts: Facts, case_id: str, llm_out: dict | None, approach: str = APPROACH) -> ImpactReport:
    shadow = facts.shadow
    category = shadow.category
    findings = list(shadow.findings)
    seen = {f.object_name for f in findings}
    if shadow.migration_ok:  # dependents the test compared and found unchanged: connected but safe
        for target in facts.dependents:
            for d in target["dependents"]:
                if d["name"] not in seen and d["name"] in shadow.checked:
                    seen.add(d["name"])
                    findings.append(Finding(d["name"], Category.SAFE,
                                            f"depends on {target['target']}; unchanged in the shadow test", "shadow"))

    if llm_out is None:
        explanation = "AI explanation unavailable; the category and findings come from the shadow test."
        safer_plan, risk = "", merge_risk(category, None)
    else:
        explanation = llm_out["explanation"].strip()
        if (note := (llm_out.get("disagreement_note") or "").strip()):
            explanation += f"\n\n**Model vs. test:** {note}"
        safer_plan = _one_step_per_line((llm_out.get("safer_plan") or "").strip())
        risk = merge_risk(category, llm_out.get("risk_score"))

    biggest = max((shadow.table_rows.get(t, 0) for t in shadow.blocking_locks), default=0)
    limitations = [
        "The shadow test runs on Pagila-sized tables"
        + (f" (largest locked table ~{biggest:,} rows)" if biggest else "")
        + "; on production-size tables locks can last much longer.",
        "Only views in `public` and SQL files in `queries/` are compared; dashboards or apps outside "
        "this repository are not covered.",
    ]
    if not any(p.get("supported") for p in facts.ml.values()):
        limitations.append("No ML prediction yet (the risk model is a placeholder).")
    if safer_plan:
        limitations.append("The safer plan is not yet verified on a shadow copy.")

    return ImpactReport(
        change_id=case_id, approach=approach, category=category, findings=findings, risk_score=risk,
        explanation=explanation, safer_plan=safer_plan, migration=facts.migration, ml_prediction=facts.ml,
        plan_verified=None, checked=list(shadow.checked), limitations=limitations,
    )


def analyze_facts(facts: Facts, case_id: str, llm: LLMClient, cache: LLMCache, log: RunLog,
                  skip_llm: bool = False, sleep: Callable[[float], None] = time.sleep) -> AnalysisResult:
    """Steps 5-8 (no database needed): ask the LLM, merge, build the report."""
    caller = _Caller(llm, cache, log, skip_llm, sleep)
    targets = [c["target"] for c in facts.changes]
    prompt = facts_prompt(facts)
    try:
        llm_out = ask_llm(facts, caller, log)
    except LLMError as e:
        status = "incomplete" if e.kind == "quota_exhausted" else "failed"
        return AnalysisResult(case_id, status, build_report(facts, case_id, None), targets,
                              error=str(e), error_kind=e.kind, llm_calls=caller.calls, prompt=prompt)
    report = build_report(facts, case_id, llm_out)
    log.event("merge", llm_category=llm_out.get("category"), category=report.category.value,
              llm_risk=llm_out.get("risk_score"), risk=report.risk_score)
    return AnalysisResult(case_id, "ok", report, targets, llm_calls=caller.calls, prompt=prompt)


# ---------------------------------------------------------------- entry point


def analyze(
    migration: str,
    case_id: str,
    llm: LLMClient,
    *,
    dbname: str = "pagila",
    shadow_dbname: str | None = None,
    queries_dir: str | None = "queries",
    lock_ms: float = DEFAULT_LOCK_MS,
    cache: LLMCache | None = None,
    runs_dir: str | Path = RUNS_DIR,
    results_dir: str | Path | None = RESULTS_DIR,
    skip_llm: bool = False,
) -> AnalysisResult:
    """Analyze one migration end to end, log every step, and save the per-case result row.

    `shadow_dbname`: reuse an existing shadow copy (cia analyze --all makes one for all cases);
    otherwise a fresh copy of `dbname` is made and dropped.
    """
    start = time.perf_counter()
    cache = cache if cache is not None else LLMCache()
    log = RunLog(case_id, runs_dir)
    log.event("run_start", case=case_id, approach=APPROACH, provider=llm.provider, model=llm.model)
    graph = None
    try:
        with connect(dbname) as conn:
            graph = LineageGraph.from_database(conn, queries_dir=queries_dir)
        if shadow_dbname:
            facts = gather_facts(migration, graph, shadow_dbname, queries_dir, lock_ms, log)
        else:
            with shadow_db(dbname) as name:
                facts = gather_facts(migration, graph, name, queries_dir, lock_ms, log)
    except psycopg.errors.ObjectInUse as e:
        result = AnalysisResult(case_id, "failed", error="can't copy the database while another session "
                                "is connected to it (close `make psql`)", error_kind="tool")
        log.event("tool_error", kind="object_in_use", message=str(e).splitlines()[0])
    except (ShadowError, psycopg.Error) as e:
        message = str(e).splitlines()[0] if str(e) else type(e).__name__
        result = AnalysisResult(case_id, "failed", error=f"tool failed: {tools.scrub(message)}", error_kind="tool")
        log.event("tool_error", kind=type(e).__name__, message=tools.scrub(message))
    else:
        result = analyze_facts(facts, case_id, llm, cache, log, skip_llm=skip_llm)

    result.duration_ms = _ms(start)
    result.log_path = log.path
    result.graph = graph
    r = result.report
    log.event("run_end", status=result.status, error_kind=result.error_kind or None,
              category=r.category.value if r and result.status == "ok" else None,
              risk=r.risk_score if r and result.status == "ok" else None,
              llm_calls=result.llm_calls, ms=result.duration_ms)
    if results_dir is not None:
        save_result(result.result_row(), results_dir)
    return result
