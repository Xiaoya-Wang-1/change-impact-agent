import csv

import pytest

from cia.agent.cache import LLMCache
from cia.agent.llm import FakeLLM
from cia.agent.pipeline import LLMCaller
from cia.agent.runlog import RunLog
from cia.baselines import chatbot
from cia.models import Category, TestCase
from eval.score import read_results, score_approach, triage


def _cases():
    return [TestCase(label.value, "pagila", "SQL", label, verified=True) for label in Category]


def test_failed_and_missing_runs_keep_their_denominators():
    rows = {
        "hard_break": {"status": "ok", "category": "lock_risk", "plan_verified": "True"},
        "silent_change": {"status": "incomplete", "category": "silent_change"},
        "safe": {"status": "failed", "category": "hard_break"},
    }
    summary, _, by_category = score_approach(_cases(), "full_agent", rows)
    assert summary["risk_cases"] == 3
    assert summary["risks_detected"] == 1
    assert summary["category_correct"] == 0
    assert summary["false_alarms"] == 0 and summary["safe_unclassified"] == 1
    assert summary["incomplete"] == summary["missing"] == 1
    assert summary["plans_passed"] == summary["plans_checked"] == 1
    assert summary["plan_coverage_on_risks"] == 0.3333
    assert next(row for row in by_category if row["expected"] == "silent_change")["unclassified"] == 1


def test_score_handles_duplicate_result_rows(tmp_path):
    with (tmp_path / "chatbot.csv").open("w", newline="") as stream:
        csv.writer(stream).writerows([
            ["case_id", "approach", "status", "category"],
            ["safe", "chatbot", "ok", "safe"],
            ["safe", "chatbot", "failed", ""],
        ])
    with pytest.raises(ValueError, match="duplicate"):
        read_results(tmp_path, "chatbot", {"safe"})


def test_triage_counts_missed_risks_only_for_measured_supported_cases():
    ml = {
        "hard_break": {"status": "ok", "category": "safe", "p_safe": "0.90"},
        "silent_change": {"status": "unsupported", "category": "", "p_safe": ""},
        "safe": {"status": "ok", "category": "safe", "p_safe": "0.99"},
    }
    rules = {label.value: {"status": "ok", "duration_ms": "50"} for label in Category if label != Category.SAFE}
    result = triage(_cases(), ml, rules)
    assert result["would_skip"] == 1
    assert result["missed_case_ids"] == "hard_break"
    assert result["shadow_ms_saved"] == 50


def test_plain_chatbot_gets_schema_and_sql_without_expected_answer(tmp_path):
    client = FakeLLM({"category": "hard_break", "risk_score": 100, "explanation": "A column is missing."})
    log = RunLog("baseline", tmp_path / "logs")
    caller = LLMCaller(client, LLMCache(tmp_path / "cache"), log, False, lambda _: None)
    case = TestCase("a", "pagila", "ALTER TABLE film DROP COLUMN title", Category.SAFE, notes="hidden answer")
    result = chatbot.run(case, {"public": {"film": {"title": "text"}}}, caller, log)
    assert result.category == Category.HARD_BREAK and caller.calls == 1
    prompt = client.calls[0][-1]["content"]
    assert "ALTER TABLE film DROP COLUMN title" in prompt and '"title": "text"' in prompt
    assert "hidden answer" not in prompt
