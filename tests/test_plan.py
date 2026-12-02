"""Safer-plan verification: the allowlist, and the verify -> feedback -> revise loop (fake AI)."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from cia.agent import pipeline
from cia.agent.cache import LLMCache
from cia.agent.llm import FakeLLM, LLMError
from cia.agent.plan import PlanCheck, check_statements
from cia.agent.runlog import RunLog
from cia.models import Category
from test_agent import GOOD, _facts

QUERIES = str(Path(__file__).parent.parent / "queries")
PLAN_OK = ["ALTER TABLE film ADD COLUMN replacement_cost_cents integer"]
PLAN_BAD = ["ALTER TABLE film ALTER COLUMN replacement_cost TYPE integer"]


# ---------------------------------------------------------------- allowlist (no database)


@pytest.mark.parametrize("sql", [
    "ALTER TABLE film ADD COLUMN x integer",
    "alter table rental_big add constraint c check (amount >= 0) not valid",
    "ALTER TABLE rental_big VALIDATE CONSTRAINT c",
    "CREATE INDEX idx ON film (title)",
    "CREATE UNIQUE INDEX CONCURRENTLY idx ON film (title)",
    "CREATE OR REPLACE VIEW v AS SELECT film_id FROM film",
    # words in quotes are fine (a lone COMMENT is rejected, so pair it with a real change)
    "ALTER TABLE film ADD COLUMN y int; COMMENT ON COLUMN film.y IS 'copy of the old title; commit to the new one'",
    "ALTER TABLE film ADD COLUMN t timestamptz DEFAULT now()",
])
def test_allowed(sql):
    assert check_statements([sql]) == []


@pytest.mark.parametrize("sql, why", [
    ("UPDATE film SET replacement_cost = 0", "not allowed"),
    ("SELECT * FROM customer", "not allowed"),
    ("DELETE FROM film", "not allowed"),
    ("DROP TABLE film", "not allowed"),
    ("COPY film TO '/tmp/x'", "not allowed"),
    ("COMMIT", "not allowed"),
    ("DO $$ BEGIN PERFORM 1; END $$", "not allowed"),
    ("ALTER SYSTEM SET work_mem = '1GB'", "not allowed"),
    ("ALTER TABLE film ADD COLUMN x text DEFAULT pg_read_file('/etc/passwd')", "pg_read_file"),
    ('ALTER TABLE film ADD COLUMN x text DEFAULT "pg_read_file"(\'x\')', "pg_read_file"),
    ("ALTER TABLE film ADD COLUMN x int DEFAULT pg_sleep(100)::text::int", "pg_sleep"),
    ("ALTER TABLE film ADD COLUMN x text DEFAULT current_setting('data_directory')", "current_setting"),
    ("CREATE VIEW v AS SELECT lo_export(1, '/tmp/x')", "lo_export"),
])
def test_rejected(sql, why):
    problems = check_statements([sql])
    assert problems and why in problems[0]


def test_statement_smuggling_is_split_and_checked():
    problems = check_statements(["ALTER TABLE film ADD COLUMN x int; DELETE FROM film"])
    assert len(problems) == 1 and "DELETE" in problems[0]


def test_comment_only_plan_is_rejected():
    assert "only of COMMENT" in check_statements(["COMMENT ON TABLE film IS 'pending change'"])[0]
    assert check_statements(["ALTER TABLE film ADD COLUMN x int", "COMMENT ON COLUMN film.x IS 'new'"]) == []


def test_empty_and_too_long():
    assert "empty" in check_statements([])[0]
    assert "too many" in check_statements([f"ALTER TABLE film ADD COLUMN c{i} int" for i in range(11)])[0]


def test_plan_sql_is_validated():
    data, _ = pipeline.parse_reply('{"risk_score": 50, "explanation": "x", "plan_sql": "ALTER TABLE a ADD b int"}')
    assert data["plan_sql"] == ["ALTER TABLE a ADD b int"]  # a single string is accepted
    assert pipeline.parse_reply('{"risk_score": 50, "explanation": "x", "plan_sql": [1]}')[0] is None


# ---------------------------------------------------------------- verify -> revise loop (fake AI, fake verifier)


@pytest.fixture
def env(tmp_path):
    return SimpleNamespace(cache=LLMCache(tmp_path / "cache"), log=RunLog("t", tmp_path / "runs"))


class FakeVerifier:
    """Returns scripted PlanChecks and records which plan_sql it was given."""

    def __init__(self, *statuses: str):
        self.statuses = list(statuses)
        self.seen: list[list[str]] = []

    def __call__(self, statements):
        self.seen.append(statements)
        status = self.statuses[min(len(self.seen), len(self.statuses)) - 1]
        return PlanCheck(status, [f"- result: {status}", "- overall category: silent_change"])


def _run(env, llm, verifier, facts=None):
    return pipeline.analyze_facts(facts or _facts(), "t", llm, env.cache, env.log,
                                  sleep=lambda s: None, verifier=verifier)


def test_plan_passes_first_time(env):
    v = FakeVerifier("passed")
    r = _run(env, FakeLLM({**GOOD, "plan_sql": PLAN_OK}), v)
    assert r.report.plan_verified is True and r.llm_calls == 1
    assert v.seen == [PLAN_OK] and [c["status"] for c in r.plan_checks] == ["passed"]
    assert not any("safer plan" in item for item in r.report.limitations)


def test_failed_plan_is_revised(env):
    llm = FakeLLM({**GOOD, "plan_sql": PLAN_BAD, "safer_plan": "bad plan"},
                  {**GOOD, "plan_sql": PLAN_OK, "safer_plan": "good plan", "explanation": "changed my mind"})
    r = _run(env, llm, FakeVerifier("failed", "passed"))
    assert r.report.plan_verified is True and r.llm_calls == 2
    assert r.report.safer_plan == "good plan"
    assert r.report.explanation == GOOD["explanation"]  # explanation stays from the facts-based first reply
    feedback = llm.calls[1][-1]["content"]
    assert "did not pass" in feedback and "overall category: silent_change" in feedback
    assert llm.calls[1][-2]["role"] == "assistant"  # the AI sees its own previous answer


def test_gives_up_after_max_revisions(env):
    r = _run(env, FakeLLM({**GOOD, "plan_sql": PLAN_BAD}), FakeVerifier("failed"))
    assert r.status == "ok" and r.report.plan_verified is False
    assert len(r.plan_checks) == pipeline.MAX_REVISIONS + 1 and r.llm_calls == pipeline.MAX_REVISIONS + 1
    assert any("failed verification" in item for item in r.report.limitations)


def test_rejected_plan_gets_told_why(env):
    llm = FakeLLM({**GOOD, "plan_sql": ["UPDATE film SET x = 1"]}, {**GOOD, "plan_sql": PLAN_OK})
    r = _run(env, llm, FakeVerifier("rejected", "passed"))
    assert "rejected without running" in llm.calls[1][-1]["content"]
    assert r.report.plan_verified is True


def test_untestable_plan_is_not_revised(env):
    r = _run(env, FakeLLM({**GOOD, "plan_sql": ["CREATE INDEX CONCURRENTLY i ON film (title)"]}),
             FakeVerifier("untestable"))
    assert r.report.plan_verified is None and r.llm_calls == 1 and len(r.plan_checks) == 1
    assert any("could not be verified" in item for item in r.report.limitations)


def test_safe_change_needs_no_plan(env):
    v = FakeVerifier("passed")
    r = _run(env, FakeLLM({**GOOD, "plan_sql": []}), v, facts=_facts(category=Category.SAFE, findings=[]))
    assert v.seen == [] and r.report.plan_verified is None


def test_revision_error_keeps_the_case(env):
    r = _run(env, FakeLLM({**GOOD, "plan_sql": PLAN_BAD}, LLMError("quota_exhausted", "no quota")),
             FakeVerifier("failed"))
    assert r.status == "ok" and r.report.plan_verified is False and len(r.plan_checks) == 1


def test_plan_verified_reaches_the_results_row(env):
    r = _run(env, FakeLLM({**GOOD, "plan_sql": PLAN_OK}), FakeVerifier("passed"))
    assert r.result_row()["plan_verified"] is True


# ---------------------------------------------------------------- real shadow test (needs `make up`)


def _db_available() -> bool:
    try:
        import psycopg

        from cia.db import conninfo

        with psycopg.connect(conninfo(), connect_timeout=2):
            return True
    except Exception:
        return False


db = pytest.mark.skipif(not _db_available(), reason="needs the Pagila database (run `make up`)")


@db
def test_verify_plan_on_the_database():
    from cia.agent.plan import verify_plan

    assert verify_plan(PLAN_OK, None, QUERIES).status == "passed"  # nullable column: nothing changes
    bad = verify_plan(PLAN_BAD, None, QUERIES)  # rounds values: the inventory report changes
    assert bad.status == "failed" and any("silent_change" in line for line in bad.lines)
    assert verify_plan(["UPDATE film SET replacement_cost = 0"], None, QUERIES).status == "rejected"


@db
def test_rejected_plan_never_touches_the_database():
    from cia.agent.plan import verify_plan
    from cia.db import connect

    with connect() as conn:
        before = conn.execute("SELECT sum(replacement_cost) FROM film").fetchone()[0]
    verify_plan(["ALTER TABLE film ADD COLUMN x int; UPDATE film SET replacement_cost = 0"], None, QUERIES)
    with connect() as conn:
        assert conn.execute("SELECT sum(replacement_cost) FROM film").fetchone()[0] == before


def test_split_sql_respects_quotes():
    from cia.agent.plan import split_sql

    assert split_sql("COMMENT ON TABLE film IS 'a; b'; ALTER TABLE film ADD x int;") == [
        "COMMENT ON TABLE film IS 'a; b'", "ALTER TABLE film ADD x int"]
    assert split_sql("CREATE VIEW v AS SELECT $$x;y$$ AS s; -- note; here\nALTER TABLE a ADD b int") == [
        "CREATE VIEW v AS SELECT $$x;y$$ AS s", "ALTER TABLE a ADD b int"]
    assert split_sql("COMMENT ON TABLE f IS 'it''s; fine'") == ["COMMENT ON TABLE f IS 'it''s; fine'"]


# ---------------------------------------------------------------- data must never leak through error messages


@pytest.mark.parametrize("sql, fn", [
    ("ALTER TABLE film ADD COLUMN x int DEFAULT query_to_xml('select email from customer', false, false, '')::text::int",
     "query_to_xml"),
    ("ALTER TABLE film ADD COLUMN x xml DEFAULT table_to_xml('customer', false, false, '')", "table_to_xml"),
    ("ALTER TABLE film ADD COLUMN x xml DEFAULT database_to_xml(false, false, '')", "database_to_xml"),
    ("ALTER TABLE film ADD COLUMN x text DEFAULT xpath('/a', '<a/>')::text", "xpath"),
])
def test_query_running_functions_are_rejected(sql, fn):
    problems = check_statements([sql])
    assert problems and fn in problems[0]


def test_scrub_removes_values_that_contain_quotes():
    from cia.agent.tools import scrub

    msg = 'invalid input syntax for type integer: "<table xmlns:xsi="http://x"><email>mary@x.org</email></table>"'
    assert "@" not in scrub(msg) and scrub(msg).endswith("<value>")
    assert "@" not in scrub('column "' + "a" * 70 + '@x.org"')  # longer than any identifier: data
    assert scrub('column "replacement_cost" does not exist') == 'column "replacement_cost" does not exist'
    assert len(scrub("x" * 1000)) < 320


@db
def test_error_message_cannot_carry_data_to_the_ai():
    """Even if a query-running function got past the allowlist, the summary sent back has no values."""
    from cia.agent.tools import shadow_facts
    from cia.shadow import run_shadow_test

    probe = ("ALTER TABLE film ADD COLUMN x int DEFAULT regexp_replace(query_to_xml("
             "'select email from customer limit 2', false, false, '')::text, E'\\\\s', '', 'g')::int")
    r = run_shadow_test(probe, queries_dir=QUERIES)  # rolled back
    assert "@" in r.error  # the raw error really does contain email addresses ...
    assert not any("@" in line for line in shadow_facts(r))  # ... but nothing that goes to the AI does


# ---------------------------------------------------------------- view definitions sent to the AI


def _graph_with_views():
    from cia.lineage import LineageGraph

    schema = {"public": {"address": {"address_id": "int", "phone": "text"},
                         "customer_list": {"phone": "text"}, "big_view": {"phone": "text"}}}
    views = {"public.customer_list": "SELECT a.phone FROM address a",
             "public.big_view": "SELECT a.phone FROM address a -- " + "x" * 3000}
    return LineageGraph.build(schema, views, {"query:report": "SELECT phone FROM address"})


def test_view_definitions_only_for_affected_views():
    from cia.agent import tools

    g = _graph_with_views()
    deps = tools.find_dependents(g, ["public.address.phone"])
    defs = tools.view_definitions(g, deps)
    assert set(defs) == {"public.big_view", "public.customer_list"}  # the project query is not a view
    assert defs["public.customer_list"] == "SELECT a.phone FROM address a"
    assert defs["public.big_view"].endswith("(truncated)") and len(defs["public.big_view"]) < 2100


def test_prompt_section_only_when_views_are_affected():
    with_views = _facts()
    with_views.views = {"public.customer_list": "SELECT a.phone FROM address a"}
    prompt = pipeline.facts_prompt(with_views)
    assert "Definitions of the affected views (SQL code only, no row data)" in prompt
    assert "SELECT a.phone FROM address a" in prompt and "_v2" in prompt
    assert "Definitions of the affected views" not in pipeline.facts_prompt(_facts())  # unchanged prompt


@db
def test_view_definition_sent_matches_postgres():
    from cia.agent import tools
    from cia.db import connect
    from cia.lineage import LineageGraph

    with connect() as conn:
        g = LineageGraph.from_database(conn, queries_dir=QUERIES)
        pg = conn.execute("SELECT pg_get_viewdef('public.customer_list'::regclass, true)").fetchone()[0]
    defs = tools.view_definitions(g, tools.find_dependents(g, ["address.phone"]))
    assert set(defs) == {"public.customer_list", "public.staff_list"}
    assert defs["public.customer_list"] == pg.strip()


def test_view_hint_is_repeated_in_feedback_only_when_views_are_affected(env):
    facts = _facts()
    facts.views = {"public.customer_list": "SELECT a.phone FROM address a"}
    llm = FakeLLM({**GOOD, "plan_sql": PLAN_BAD}, {**GOOD, "plan_sql": PLAN_OK})
    _run(env, llm, FakeVerifier("failed", "passed"), facts=facts)
    assert "_v2" in llm.calls[1][-1]["content"]

    llm2 = FakeLLM({**GOOD, "plan_sql": PLAN_BAD}, {**GOOD, "plan_sql": PLAN_OK})
    _run(env, llm2, FakeVerifier("failed", "passed"))  # no views affected
    assert "_v2" not in llm2.calls[1][-1]["content"]
