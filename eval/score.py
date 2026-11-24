"""Scoring.  Owner: Cassandra Wang

TODO: for each approach, run it on every TestCase and compare ImpactReport to the answer:
- detection: did it catch the problem (category != safe when expected != safe)?
- false alarms: flagged something that is actually safe
- severity: exact category match
- safer plans: % of the agent's plans that pass on the shadow DB
Output one results table: approach x metric -> outputs/results.csv
"""
