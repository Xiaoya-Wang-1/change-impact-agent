"""Comparison approaches.  Owner: Cassandra Wang (lineage_only: Aitong Yi)

Each baseline is a function `run(case: TestCase) -> ImpactReport`:
- chatbot.py       plain LLM, given only the migration text and schema
- lineage_only.py  everything downstream of the changed object = hard_break
- rules_only.py    same shadow tests as the agent, fixed rules instead of the LLM
"""
