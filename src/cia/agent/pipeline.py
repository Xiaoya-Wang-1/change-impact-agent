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
- The safer plan is verified: the LLM writes `plan_sql` (first, safe phase only), the system
  checks it against an allowlist and runs it on the same shadow copy (rolled back). If it doesn't
  pass, the LLM gets a metadata summary and revises, at most MAX_REVISIONS times (see plan.py).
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
from cia.agent.plan import PlanCheck, Verifier, make_verifier
from cia.agent.runlog import RESULTS_DIR, RUNS_DIR, RunLog, save_result
from cia.db import connect
from cia.lineage import LineageGraph
from cia.models import Category, Finding, ImpactReport
from cia.shadow import ShadowError, ShadowResult, run_shadow_test, shadow_db
from cia.shadow.runner import DEFAULT_LOCK_MS

APPROACH = "full_agent"
MAX_ATTEMPTS = 3  # per LLM call, for retryable errors (rate limit, 5xx, network)
MAX_INVALID = 1  # extra tries when the reply isn't valid JSON
MAX_REVISIONS = 2  # times the LLM may revise a safer plan that failed verification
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
6. The model prediction gives no reasons: never guess why the model predicted something.
   Fill disagreement_note only in these cases, in at most two sentences, otherwise leave it empty:
   - the prediction's category differs from the shadow test: say the shadow test result is used;
   - the prediction changes with table size (e.g. safe at the current size but lock_risk at
     50,000,000 rows): say the change may block a production-size table, because our test
     tables are small.
7. plan_sql: the SQL statements of the FIRST phase of your safer plan, the part that can run right
   now without breaking or changing anything that exists (e.g. ADD COLUMN, CREATE INDEX,
   ADD CONSTRAINT ... NOT VALID, VALIDATE CONSTRAINT, CREATE VIEW). Only ALTER TABLE, CREATE INDEX,
   CREATE VIEW and COMMENT ON are allowed: no SELECT, INSERT, UPDATE, DELETE, DROP or transaction
   statements. Describe data backfills and later steps in safer_plan instead. The system tests
   plan_sql on a disposable copy: it passes only if nothing errors, no view or query result
   changes and no table stays locked. Use an empty list only when the category is safe.
   When the plan adds a column that replaces an existing one, give it the existing column's exact
   type from "Columns of ..." (e.g. numeric(5,2), not numeric).

Reply with only a JSON object:
{"category": "<shadow test category>",
 "risk_score": <integer 0-100>,
 "explanation": "<2-5 sentences for an engineer: what breaks or changes, and why>",
 "safer_plan": "<numbered steps for a safer way to make this change; SQL in backticks; empty if already safe>",
 "plan_sql": ["<statement>", "..."],
 "disagreement_note": "<empty, or why the model prediction and the test disagree>"}"""


# ---------------------------------------------------------------- results


@dataclass
class Facts:
    migration: str
    changes: list[dict]
    dependents: list[dict]
    ml: dict
    shadow: ShadowResult
    views: dict[str, str] = field(default_factory=dict)  # affected view -> SQL definition (code, no data)
    tables: dict[str, list[tuple[str, str]]] = field(default_factory=dict)  # changed table -> (column, type)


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
    plan_checks: list[dict] = field(default_factory=list)  # one per verification attempt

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
    views = tools.view_definitions(graph, dependents)
    tables = tools.table_columns(graph, [c["target"] for c in changes])
    log.event("tool", name="find_dependents", ms=_ms(t), views_sent=sorted(views),
              result=[{"target": d["target"], "n": len(d["dependents"])} for d in dependents])

    t = time.perf_counter()
    ml = tools.predict_risk(migration, dbname=shadow_dbname, queries_dir=queries_dir, graph=graph)
    log.event("tool", name="predict_risk", ms=_ms(t),
              result={k: v.get("category") if v.get("supported") else "unsupported" for k, v in ml.items()})

    t = time.perf_counter()
    shadow = run_shadow_test(migration, dbname=shadow_dbname, queries_dir=queries_dir, lock_ms=lock_ms)
    if not shadow.migration_ok and shadow.category == Category.SAFE:
        raise ShadowError(shadow.note or shadow.error)
    log.event("tool", name="run_shadow_test", ms=_ms(t), result={
        "category": shadow.category.value, "migration_ok": shadow.migration_ok,
        "n_findings": len(shadow.findings), "checked": len(shadow.checked)})
    return Facts(migration, changes, dependents, ml, shadow, views, tables)


def facts_prompt(f: Facts) -> str:
    """The user message: every fact as plain text. Metadata only; see tools.scrub()."""
    lines = ["Migration:", f.migration.strip(), "", "Changed objects:"]
    lines += [f"- {c['target']} ({c['action']})" for c in f.changes] or ["- none recognised"]
    for table, cols in f.tables.items():  # names and types only, never rows
        lines += ["", f"Columns of {table} (name and type, before the change):"]
        lines += [f"- {col} {typ}" for col, typ in cols]
    lines += ["", "Dependents (from the dependency map):"]
    deps = [d for t in f.dependents for d in t["dependents"]]
    lines += [f"- {d['name']} ({d['kind']}, depth {d['depth']})" for d in deps] or ["- none found"]
    lines += ["", "Shadow test (real test results, on a disposable copy, rolled back):"]
    lines += tools.shadow_facts(f.shadow)
    lines += ["", "Model prediction (not a test result):"]
    lines += tools.ml_facts(f.ml)
    if f.views:  # only when the change reaches views, so other prompts (and their cache) are unchanged
        lines += ["", "Definitions of the affected views (SQL code only, no row data):"]
        for name, sql in f.views.items():
            lines += [f"-- {name}", sql]
        lines += ["Note: CREATE OR REPLACE VIEW can only add columns at the end; it cannot drop, rename or "
                  "reorder columns. To remove a column from a view, the first phase can create a new view "
                  "(for example <view>_v2) next to the old one."]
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
    plan_sql = data.get("plan_sql") or []
    if isinstance(plan_sql, str):  # tolerate a single statement given as a string
        plan_sql = [plan_sql]
    if not isinstance(plan_sql, list) or not all(isinstance(x, str) for x in plan_sql):
        return None, "plan_sql must be a list of SQL strings"
    data["plan_sql"] = [x.strip() for x in plan_sql if x.strip()]
    return data, ""


def _backoff(kind: str, attempt: int) -> float:
    """Wait before retrying when the provider didn't say how long.

    A rate limit is usually per minute, so 2 s / 4 s gave up inside the same window (this
    happened on a full run): wait 20 s, then 40 s. Server errors are short blips: 2 s, 4 s.
    """
    return 20.0 * attempt if kind == "rate_limit" else 2.0 ** attempt


class LLMCaller:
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
                wait = None if last else min(e.retry_after or _backoff(e.kind, attempt), 60.0)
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


def ask_llm(messages: list[Message], caller: LLMCaller, log: RunLog) -> tuple[dict, list[Message]]:
    """Send the conversation, validate the JSON, retry once if it's invalid. Raises LLMError.

    Returns the data and the conversation with the accepted reply appended (for revisions).
    """
    for tries in range(MAX_INVALID + 1):
        reply = caller(messages)
        data, problem = parse_reply(reply.text)
        if data is not None:
            if not reply.cached:  # only replies that passed validation are cached
                caller.cache.put(caller.llm.provider, caller.llm.model, messages, reply)
            return data, messages + [{"role": "assistant", "content": reply.text}]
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


VIEW_HINT = ("Hint: CREATE OR REPLACE VIEW cannot drop, rename or reorder view columns. To stop using a "
             "column, the first phase can create NEW views (for example <view>_v2) with the same query minus "
             "that column, so readers can switch over before anything is dropped.")


def verify_and_revise(llm_out: dict, convo: list[Message], verifier: Verifier, caller: LLMCaller,
                      log: RunLog, hint: str = "") -> tuple[dict, list[dict], PlanCheck]:
    """Test plan_sql on the shadow copy; on failure send the summary back and let the LLM revise.

    Only safer_plan / plan_sql are taken from a revision: the explanation and risk score stay
    from the first reply, which reasoned about the facts.
    """
    checks: list[dict] = []
    for attempt in range(1, MAX_REVISIONS + 2):
        statements = llm_out.get("plan_sql") or []
        t = time.perf_counter()
        check = verifier(statements)
        log.event("plan_check", attempt=attempt, status=check.status, plan_sql=statements,
                  summary=check.lines, ms=_ms(t))
        checks.append({"attempt": attempt, "status": check.status, "plan_sql": statements, "lines": check.lines})
        if check.status not in ("failed", "rejected") or attempt > MAX_REVISIONS:
            return llm_out, checks, check
        what = ("was rejected without running" if check.status == "rejected"
                else "was tested on a disposable copy and did not pass")
        convo = convo + [{"role": "user", "content":
                          f"Your plan_sql {what}:\n" + "\n".join(check.lines) +
                          "\nRevise the plan so that its first phase changes nothing that exists now. "
                          + (f"{hint} " if hint else "") + "Reply with the same JSON object."}]
        try:
            revised, convo = ask_llm(convo, caller, log)
        except LLMError as e:  # keep the last plan; the case itself is still fine
            log.event("plan_revision_failed", kind=e.kind, message=str(e)[:200])
            return llm_out, checks, check
        llm_out = {**llm_out, "safer_plan": revised.get("safer_plan", ""), "plan_sql": revised.get("plan_sql", [])}
    raise AssertionError("unreachable")


def build_report(facts: Facts, case_id: str, llm_out: dict | None, approach: str = APPROACH,
                 plan_check: PlanCheck | None = None, plan_attempts: int = 0) -> ImpactReport:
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
        limitations.append("The risk model did not return a prediction for this migration.")
    if safer_plan and plan_check is None:
        limitations.append("The safer plan was not verified on a shadow copy.")
    elif plan_check is not None and plan_check.status != "passed":
        reason = plan_check.lines[0].lstrip("- ") if plan_check.lines else plan_check.status
        verdict = {"failed": f"failed verification on a shadow copy after {plan_attempts} attempt(s)",
                   "rejected": f"was rejected by the safety check after {plan_attempts} attempt(s)"}.get(
                       plan_check.status, "could not be verified on a shadow copy")
        limitations.append(f"The safer plan {verdict}: {reason}")

    return ImpactReport(
        change_id=case_id, approach=approach, category=category, findings=findings, risk_score=risk,
        explanation=explanation, safer_plan=safer_plan, migration=facts.migration, ml_prediction=facts.ml,
        plan_verified=plan_check.verified if plan_check else None, checked=list(shadow.checked),
        limitations=limitations,
    )


def analyze_facts(facts: Facts, case_id: str, llm: LLMClient, cache: LLMCache, log: RunLog,
                  skip_llm: bool = False, sleep: Callable[[float], None] = time.sleep,
                  verifier: Verifier | None = None) -> AnalysisResult:
    """Steps 5-8: ask the LLM, verify its plan (if a verifier is given), merge, build the report.

    Without a verifier no database is needed (unit tests); plan_verified then stays None.
    """
    caller = LLMCaller(llm, cache, log, skip_llm, sleep)
    targets = [c["target"] for c in facts.changes]
    prompt = facts_prompt(facts)
    messages: list[Message] = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}]
    try:
        llm_out, convo = ask_llm(messages, caller, log)
    except LLMError as e:
        status = "incomplete" if e.kind == "quota_exhausted" else "failed"
        return AnalysisResult(case_id, status, build_report(facts, case_id, None), targets,
                              error=str(e), error_kind=e.kind, llm_calls=caller.calls, prompt=prompt)
    checks: list[dict] = []
    last: PlanCheck | None = None
    if verifier is not None and facts.shadow.category != Category.SAFE:
        llm_out, checks, last = verify_and_revise(llm_out, convo, verifier, caller, log,
                                                  hint=VIEW_HINT if facts.views else "")
    report = build_report(facts, case_id, llm_out, plan_check=last, plan_attempts=len(checks))
    log.event("merge", llm_category=llm_out.get("category"), category=report.category.value,
              llm_risk=llm_out.get("risk_score"), risk=report.risk_score, plan_verified=report.plan_verified)
    return AnalysisResult(case_id, "ok", report, targets, llm_calls=caller.calls, prompt=prompt,
                          plan_checks=checks)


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

    def run(shadow_name: str) -> AnalysisResult:  # facts, AI and plan check all use this one copy
        facts = gather_facts(migration, graph, shadow_name, queries_dir, lock_ms, log)
        return analyze_facts(facts, case_id, llm, cache, log, skip_llm=skip_llm,
                             verifier=make_verifier(shadow_name, queries_dir, lock_ms))

    try:
        with connect(dbname) as conn:
            graph = LineageGraph.from_database(conn, queries_dir=queries_dir)
        if shadow_dbname:
            result = run(shadow_dbname)
        else:
            with shadow_db(dbname) as name:
                result = run(name)
    except psycopg.errors.ObjectInUse as e:
        result = AnalysisResult(case_id, "failed", error="can't copy the database while another session "
                                "is connected to it (close `make psql`)", error_kind="tool")
        log.event("tool_error", kind="object_in_use", message=str(e).splitlines()[0])
    except (ShadowError, psycopg.Error) as e:
        message = str(e).splitlines()[0] if str(e) else type(e).__name__
        result = AnalysisResult(case_id, "failed", error=f"tool failed: {tools.scrub(message)}", error_kind="tool")
        log.event("tool_error", kind=type(e).__name__, message=tools.scrub(message))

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
