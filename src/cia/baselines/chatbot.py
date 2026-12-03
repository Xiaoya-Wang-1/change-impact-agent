"""The same LLM with only the migration and schema metadata."""

import json

from cia.agent.llm import LLMError
from cia.agent.pipeline import LLMCaller, ask_llm
from cia.agent.runlog import RunLog
from cia.agent.tools import scrub
from cia.lineage.parse import Schema
from cia.models import Category, ImpactReport, TestCase

SYSTEM = """Review this PostgreSQL migration using only the SQL and the schema.
Choose hard_break (an error), silent_change (a change in existing results or values),
lock_risk (a long blocking lock), or safe. Reply only with JSON containing category,
risk_score (0-100), and explanation (one or two sentences)."""


def run(case: TestCase, schema: Schema, caller: LLMCaller, log: RunLog) -> ImpactReport:
    data, _ = ask_llm([
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Schema (column names and types):\n{json.dumps(schema, sort_keys=True)}"
                                    f"\n\nMigration:\n{scrub(case.migration)}"},
    ], caller, log)
    try:
        category = Category(data.get("category"))
    except ValueError as error:
        raise LLMError("invalid_output", "Chatbot returned an unknown category") from error
    return ImpactReport(case.id, "chatbot", category, risk_score=data["risk_score"],
                        explanation=data["explanation"].strip(), migration=case.migration)
