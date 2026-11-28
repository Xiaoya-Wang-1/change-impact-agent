"""Baseline: what a plain dependency tool would say.

Everything downstream of the changed object is reported as hard_break,
and a change with nothing downstream is reported as safe. No testing, no AI.
"""

from __future__ import annotations

from cia.lineage import LineageGraph, changed_objects
from cia.models import Category, Finding, ImpactReport, TestCase

APPROACH = "lineage_only"


def run(case: TestCase, graph: LineageGraph) -> ImpactReport:
    findings: dict[str, Finding] = {}
    for changed in changed_objects(case.migration):
        try:
            impacts = graph.downstream(changed.target)
        except KeyError:
            continue  # e.g. a column that doesn't exist yet (ADD COLUMN)
        for impact in impacts:
            findings.setdefault(
                impact.name,
                Finding(
                    object_name=impact.name,
                    category=Category.HARD_BREAK,
                    evidence=f"depends on {changed.target} ({changed.action}), depth {impact.depth}",
                    source=APPROACH,
                ),
            )
    category = Category.HARD_BREAK if findings else Category.SAFE
    return ImpactReport(
        change_id=case.id,
        approach=APPROACH,
        category=category,
        findings=list(findings.values()),
        risk_score=100.0 if findings else 0.0,
        explanation=f"{len(findings)} downstream object(s) found in the dependency map.",
    )
