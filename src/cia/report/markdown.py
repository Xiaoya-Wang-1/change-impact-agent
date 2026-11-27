"""Render the shared report model and its dependency diagram."""

from __future__ import annotations

from cia.lineage import LineageGraph, to_mermaid
from cia.models import ImpactReport


def _table_cell(value: object) -> str:
    return " ".join(str(value).splitlines()).replace("|", r"\|")


def render_markdown(
    report: ImpactReport,
    graph: LineageGraph,
    targets: list[str],
) -> str:
    """Format an ImpactReport using the existing lineage diagram renderer."""
    lines = [
        f"# Change impact report — {report.change_id}",
        "",
        f"**Approach** · {report.approach}",
        f"**Risk score** · {report.risk_score:g}/100",
        f"**Overall category** · `{report.category.value}`",
        "",
        report.explanation or "",
        "",
        "## Findings",
        "",
    ]
    if report.findings:
        lines.extend([
            "| Object | Category | Evidence | Source |",
            "| --- | --- | --- | --- |",
        ])
        for finding in report.findings:
            cells = (
                finding.object_name,
                finding.category.value,
                finding.evidence,
                finding.source,
            )
            lines.append("| " + " | ".join(map(_table_cell, cells)) + " |")
    else:
        lines.append("No findings were reported.")

    categories = {
        finding.object_name: finding.category for finding in report.findings
    }
    resolved_targets = []
    for target in targets:
        try:
            resolved_targets.append(graph.resolve(target))
        except KeyError:
            continue

    lines.extend(["", "## Dependency diagram", ""])
    if resolved_targets:
        lines.extend([
            "```mermaid",
            to_mermaid(graph, resolved_targets, categories),
            "```",
        ])
    else:
        lines.append("No changed target was found in the dependency graph.")

    lines.extend([
        "",
        "## Safer migration plan",
        "",
        report.safer_plan or "No safer migration plan was provided.",
    ])
    return "\n".join(lines) + "\n"
