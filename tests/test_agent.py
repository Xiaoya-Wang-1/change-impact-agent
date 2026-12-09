"""Agent tests with a fake LLM: no API key, no network, no quota. The last test also needs the database."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from cia.agent import pipeline, tools
from cia.agent.cache import LLMCache
from cia.agent.llm import FakeLLM, LLMError, from_env
from cia.agent.llm.openai_compat import _is_daily_quota
from cia.agent.runlog import RunLog, save_result
from cia.lineage import LineageGraph
from cia.models import Category, Finding
from cia.shadow import ShadowError, ShadowResult

QUERIES = str(Path(__file__).parent.parent / "queries")
MIGRATION = "ALTER TABLE film ALTER COLUMN replacement_cost TYPE integer;"
GOOD = {"category": "silent_change", "risk_score": 75, "explanation": "Values get rounded.",
        "safer_plan": "1. Add a new column.", "disagreement_note": ""}


def _facts(category=Category.SILENT_CHANGE, migration_ok=True, error="", findings=None, ms=38.4) -> pipeline.Facts:
    shadow = ShadowResult(
        category=category,
        findings=findings if findings is not None else [
            Finding("query:inventory_replacement_value", Category.SILENT_CHANGE,
                    "results differ: 2 of 2 rows changed or missing, 2 rows after", "shadow"),
            Finding("public.film.replacement_cost", Category.SILENT_CHANGE, "column values changed (1000 rows)",
                    "shadow"),
        ],
        migration_ok=migration_ok, error=error, duration_ms=ms,
        locks={"public.film": "AccessExclusiveLock"}, table_rows={"public.film": 1000},
        checked=["public.film_list", "query:inventory_replacement_value"],
    )
    return pipeline.Facts(
        migration=MIGRATION,
        changes=[{"target": "public.film.replacement_cost", "action": "alter_column"}],
        dependents=[{"target": "public.film.replacement_cost", "known": True, "dependents": [
            {"name": "query:inventory_replacement_value", "kind": "query", "depth": 1},
            {"name": "public.film_list", "kind": "view", "depth": 1}]}],
        ml=tools.predict_risk(MIGRATION),
        shadow=shadow,
    )


@pytest.fixture
def env(tmp_path):
    return SimpleNamespace(cache=LLMCache(tmp_path / "cache"), log=RunLog("t", tmp_path / "runs"), tmp=tmp_path)


@pytest.fixture(autouse=True)
def no_trained_model(monkeypatch, tmp_path):
    import cia.ml

    monkeypatch.setattr(cia.ml, "MODEL_PATH", tmp_path / "missing.joblib")


def _run(env, llm, facts=None, **kw):
    return pipeline.analyze_facts(facts or _facts(), "t", llm, env.cache, env.log, sleep=lambda s: None, **kw)


def _events(env) -> list[dict]:
    return [json.loads(line) for line in env.log.path.read_text().splitlines()]


# ---------------------------------------------------------------- what may leave the machine


def test_scrub_removes_literal_values():
    assert tools.scrub('invalid input syntax for type integer: "abc"') == \
        "invalid input syntax for type integer: <value>"
    assert tools.scrub('value "99999999999" is out of range for type integer') == \
        "value <value> is out of range for type integer"
    assert tools.scrub("Key (email)=(a@b.com) already exists.") == "Key (email)=(<value>) already exists."
    assert tools.scrub("Failing row contains (1, 'Bob', null).") == "Failing row contains (<values>)."
    assert tools.scrub("WHERE name = 'O''Brien'") == "WHERE name = '<value>'"
    # identifiers and keywords stay readable
    assert tools.scrub('column "replacement_cost" of relation "film"') == 'column "replacement_cost" of relation "film"'


def test_prompt_has_no_values_or_exact_timings():
    facts = _facts(category=Category.HARD_BREAK, migration_ok=False, findings=[],
                   error='invalid input syntax for type integer: "abc"', ms=1234.5)
    prompt = pipeline.facts_prompt(facts)
    assert '"abc"' not in prompt and "<value>" in prompt
    assert "1234" not in prompt and "over the 100 ms lock threshold" in prompt  # bucketed: stable cache key
    assert "Model prediction (not a test result)" in prompt
    assert "ML model not trained" in prompt


def test_prompt_lists_changed_table_columns_with_types():
    graph = LineageGraph.build({"public": {"film": {"film_id": "integer", "replacement_cost": "numeric(5,2)"},
                                           "actor": {"actor_id": "integer"}}})
    tables = tools.table_columns(graph, ["film.replacement_cost", "public.film", "new_table"])
    assert tables == {"public.film": [("film_id", "integer"), ("replacement_cost", "numeric(5,2)")]}
    facts = _facts()
    facts.tables = tables
    prompt = pipeline.facts_prompt(facts)
    assert "Columns of public.film (name and type, before the change):" in prompt
    assert "- replacement_cost numeric(5,2)" in prompt and "actor" not in prompt
    assert "Columns of" not in pipeline.facts_prompt(_facts())  # no table known: section left out


def test_missing_model_has_the_agreed_shape():
    p = tools.predict_risk(MIGRATION)
    assert set(p) == {"actual", "production"}
    assert p["production"]["table_rows"] == tools.PRODUCTION_ROWS
    assert all(v["supported"] is False and v["probabilities"] == {} for v in p.values())


def test_unperformed_shadow_test_is_a_tool_failure(env, monkeypatch):
    monkeypatch.setattr(pipeline, "run_shadow_test", lambda *args, **kwargs: ShadowResult(
        Category.SAFE, migration_ok=False, note="Not testable inside a transaction.",
    ))
    with pytest.raises(ShadowError, match="Not testable"):
        pipeline.gather_facts("CREATE INDEX CONCURRENTLY ix ON film(title)", LineageGraph(),
                              "shadow_test", QUERIES, 100, env.log)


# ---------------------------------------------------------------- validation and merge rules


def test_parse_reply():
    assert pipeline.parse_reply(json.dumps(GOOD))[0] == {**GOOD, "plan_sql": []}  # plan_sql defaults to []
    assert pipeline.parse_reply("```json\n" + json.dumps(GOOD) + "\n```")[0] == {**GOOD, "plan_sql": []}
    assert pipeline.parse_reply("not json")[0] is None
    assert pipeline.parse_reply(json.dumps({**GOOD, "risk_score": True}))[0] is None
    assert pipeline.parse_reply(json.dumps({**GOOD, "risk_score": 101}))[0] is None
    assert pipeline.parse_reply(json.dumps({**GOOD, "explanation": " "}))[0] is None


@pytest.mark.parametrize("category, llm_risk, expected", [
    (Category.SILENT_CHANGE, 75, 75), (Category.SILENT_CHANGE, 99, 90), (Category.SILENT_CHANGE, 5, 40),
    (Category.SILENT_CHANGE, None, 70), (Category.HARD_BREAK, 10, 100), (Category.LOCK_RISK, 90, 50),
    (Category.SAFE, 80, 0),
])
def test_merge_risk_facts_first(category, llm_risk, expected):
    assert pipeline.merge_risk(category, llm_risk) == expected


def test_llm_cannot_change_the_category(env):
    r = _run(env, FakeLLM({**GOOD, "category": "safe", "risk_score": 99}))
    assert r.status == "ok"
    assert r.report.category == Category.SILENT_CHANGE  # the shadow test's, not the LLM's
    assert r.report.risk_score == 90  # clamped to 40-90
    merge = [e for e in _events(env) if e["event"] == "merge"][0]
    assert merge["llm_category"] == "safe" and merge["category"] == "silent_change"


def test_plan_steps_get_their_own_lines():
    plan = "1. Add `x numeric(10,2)`. 2. Backfill it. 3. Drop the old column."
    assert pipeline._one_step_per_line(plan).splitlines() == [
        "1. Add `x numeric(10,2)`.", "2. Backfill it.", "3. Drop the old column."]


def test_report_fields(env):
    r = _run(env, FakeLLM({**GOOD, "disagreement_note": "Tables are small here."}))
    rep = r.report
    assert rep.migration == MIGRATION and rep.plan_verified is None and rep.ml_prediction
    assert rep.checked == ["public.film_list", "query:inventory_replacement_value"]
    assert "Model vs. test" in rep.explanation
    safe = {f.object_name for f in rep.findings if f.category == Category.SAFE}
    assert safe == {"public.film_list"}  # compared and unchanged: connected but safe
    assert set(rep.affected) == {"query:inventory_replacement_value", "public.film.replacement_cost"}
    assert any("was not verified" in item for item in rep.limitations)  # no verifier in this test


# ---------------------------------------------------------------- cache, retries, failures


def test_valid_reply_is_cached_and_reused(env):
    first = _run(env, FakeLLM(GOOD))
    assert first.llm_calls == 1
    files = list((env.tmp / "cache" / "fake" / "fake-model").glob("*.json"))
    assert len(files) == 1
    saved = json.loads(files[0].read_text())
    assert saved["request"][0]["role"] == "system" and saved["response"]  # record of what was sent

    llm = FakeLLM(LLMError("server", "should not be called"))
    second = _run(env, llm)
    assert second.status == "ok" and second.llm_calls == 0 and llm.calls == []


def test_invalid_json_is_retried_once_and_not_cached(env):
    llm = FakeLLM("sorry, here is my answer", GOOD)
    r = _run(env, llm)
    assert r.status == "ok" and r.llm_calls == 2
    assert "not valid" in llm.calls[1][-1]["content"]  # we told it what was wrong
    assert [e["event"] for e in _events(env)].count("invalid_output") == 1


def test_invalid_twice_fails(env):
    r = _run(env, FakeLLM("nope", "still nope"))
    assert r.status == "failed" and r.error_kind == "invalid_output"
    assert not (env.tmp / "cache").exists()  # nothing invalid was cached
    assert r.report.category == Category.SILENT_CHANGE  # the facts are still reported


def test_rate_limit_is_retried(env):
    r = _run(env, FakeLLM(LLMError("rate_limit", "slow down", 429, retry_after=1.0), GOOD))
    assert r.status == "ok" and r.llm_calls == 2
    err = [e for e in _events(env) if e["event"] == "llm_error"][0]
    assert err["kind"] == "rate_limit" and err["retry_in_s"] == 1.0


def test_server_errors_give_up_after_three_attempts(env):
    r = _run(env, FakeLLM(LLMError("server", "boom", 503)))
    assert r.status == "failed" and r.llm_calls == pipeline.MAX_ATTEMPTS


@pytest.mark.parametrize("kind, status", [("quota_exhausted", "incomplete"), ("auth", "failed"),
                                          ("not_found", "failed"), ("bad_request", "failed")])
def test_non_retryable_errors_stop_at_once(env, kind, status):
    r = _run(env, FakeLLM(LLMError(kind, "no")))
    assert r.status == status and r.error_kind == kind and r.llm_calls == 1


def test_skip_llm_uses_cache_only(env):
    r = _run(env, FakeLLM(GOOD), skip_llm=True)
    assert r.status == "incomplete" and r.llm_calls == 0


def test_daily_quota_detection():
    assert _is_daily_quota(SimpleNamespace(message="Quota exceeded: GenerateRequestsPerDayPerProject", body=None))
    assert not _is_daily_quota(SimpleNamespace(message="Quota exceeded per minute", body=None))


def test_from_env_checks_settings(monkeypatch):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("LLM_MODEL", "")
    with pytest.raises(LLMError, match="LLM_MODEL"):
        from_env()
    monkeypatch.setenv("LLM_MODEL", "some-model")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    with pytest.raises(LLMError) as e:
        from_env()
    assert e.value.kind == "auth"
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    client = from_env()  # builds the client, no network call
    assert client.provider == "gemini" and client.model == "some-model"


# ---------------------------------------------------------------- logs and results


def test_run_log_never_contains_the_key(env, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key-123")
    _run(env, FakeLLM(GOOD))
    text = env.log.path.read_text()
    assert "secret-key-123" not in text
    events = [e["event"] for e in _events(env)]
    assert events[:2] == ["llm_request", "llm_call"] and "merge" in events


def test_save_result_replaces_the_cases_row(tmp_path):
    save_result({"case_id": "b", "approach": "full_agent", "status": "failed"}, tmp_path)
    save_result({"case_id": "a", "approach": "full_agent", "status": "ok"}, tmp_path)
    path = save_result({"case_id": "b", "approach": "full_agent", "status": "ok"}, tmp_path)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("case_id,approach,status,category,risk_score,n_findings,duration_ms")
    assert [line.split(",")[:3] for line in lines[1:]] == [["a", "full_agent", "ok"], ["b", "full_agent", "ok"]]


def test_report_renders_new_sections(env):
    from cia.lineage import LineageGraph
    from cia.report import render_markdown

    r = _run(env, FakeLLM(GOOD))
    graph = LineageGraph.build({"public": {"film": {"film_id": "int", "replacement_cost": "numeric"}}})
    md = render_markdown(r.report, graph, r.targets)
    for heading in ("**Change**", "## ML prediction (not a test result)", "## Safer migration plan",
                    "## What was checked", "**Limitations**"):
        assert heading in md
    assert "First-phase shadow verification" not in md
    r.report.plan_verified = True
    assert "**First-phase shadow verification** · passed" in render_markdown(r.report, graph, r.targets)


# ---------------------------------------------------------------- end to end (needs `make up`)


def _db_available() -> bool:
    try:
        import psycopg

        from cia.db import conninfo

        with psycopg.connect(conninfo(), connect_timeout=2):
            return True
    except Exception:
        return False


@pytest.mark.skipif(not _db_available(), reason="needs the Pagila database (run `make up`)")
def test_analyze_end_to_end_with_fake_llm(tmp_path):
    from cia.agent import analyze

    r = analyze(MIGRATION, "pagila-ex-002", FakeLLM(GOOD), queries_dir=QUERIES, cache=LLMCache(enabled=False),
                runs_dir=tmp_path / "runs", results_dir=tmp_path / "results")
    assert r.status == "ok", r.error
    assert r.report.category == Category.SILENT_CHANGE
    assert "query:inventory_replacement_value" in r.report.affected
    assert (tmp_path / "results" / "full_agent.csv").is_file()


def test_duration_bucket_only_splits_at_the_lock_threshold():
    # ~10 ms used to flip between "under 10 ms" and "10-100 ms", changing the prompt between runs
    assert tools.duration_bucket(9) == tools.duration_bucket(11) == tools.duration_bucket(99)
    assert tools.duration_bucket(150) == tools.duration_bucket(1900) == tools.duration_bucket(60_000)
    assert tools.duration_bucket(9) != tools.duration_bucket(150)
    assert tools.duration_bucket(50, lock_ms=20) == "over the 20 ms lock threshold"


def test_findings_order_does_not_change_the_prompt():
    a, b = _facts(), _facts()
    b.shadow.findings = list(reversed(b.shadow.findings))
    assert pipeline.facts_prompt(a) == pipeline.facts_prompt(b)


def test_rate_limit_waits_long_enough_for_a_per_minute_window(env):
    # a real full run gave up after 2 s + 4 s inside the same minute
    r = _run(env, FakeLLM(LLMError("rate_limit", "slow down", 429), GOOD))
    err = [e for e in _events(env) if e["event"] == "llm_error"][0]
    assert r.status == "ok" and err["retry_in_s"] == 20.0
    assert pipeline._backoff("server", 1) == 2.0  # server blips keep the short wait


def test_gemini_retry_delay_is_read_from_the_body():
    from cia.agent.llm.openai_compat import _retry_after

    e = SimpleNamespace(response=SimpleNamespace(headers={}), body=[{"error": {"details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "33s"}]}}])
    assert _retry_after(e) == 33.0
    assert _retry_after(SimpleNamespace(response=SimpleNamespace(headers={}), body=None)) is None
