"""AI agent.  Owner: Xiaoya Wang

A fixed pipeline (pipeline.py): the code runs parse_migration -> find_dependents -> predict_risk
-> run_shadow_test, then one LLM call explains the facts and writes a safer plan. Facts first:
the category always comes from the shadow test. The LLM never sees row data and never runs SQL.

    uv run cia analyze eval/testset/pagila-ex-002.yaml

Step 1 (done): LLM adapter (llm/), cache, run log, pipeline, `cia analyze`.
TODO step 1.5: `cia runs` statistics.
TODO step 2: verify the safer plan on a shadow copy (plan_verified), judge differences.
"""

from cia.agent.pipeline import AnalysisResult, analyze

__all__ = ["AnalysisResult", "analyze"]
