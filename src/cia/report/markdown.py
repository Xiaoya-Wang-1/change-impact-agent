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
    ]
    if report.migration:
        lines.extend(["**Change**", "", "```sql", report.migration.strip(), "```", ""])
    lines.extend([
        report.explanation or "",
        "",
        "## Findings",
        "",
    ])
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

    if report.ml_prediction is not None:
        lines.extend(["", "## ML prediction (not a test result)", ""])
        lines.extend(_ml_lines(report.ml_prediction))

    lines.extend([
        "",
        "## Safer migration plan",
        "",
        report.safer_plan or "No safer migration plan was provided.",
    ])
    if report.plan_verified is not None:
        verdict = "passed" if report.plan_verified else "failed"
        lines.extend(["", f"**First-phase shadow verification** · {verdict}"])

    if report.checked or report.limitations:
        lines.extend(["", "## What was checked", ""])
        if report.checked:
            lines.append(f"Compared {len(report.checked)} views/queries before and after the change: "
                         + ", ".join(f"`{name.removeprefix('public.')}`" for name in report.checked) + ".")
        if report.limitations:
            lines.extend(["", "**Limitations**", ""])
            lines.extend(f"- {item}" for item in report.limitations)
    return "\n".join(lines) + "\n"


def _ml_lines(prediction: dict) -> list[str]:
    """One line per scenario ("actual" table size, "production" size)."""
    out = []
    for scenario, p in prediction.items():
        rows = p.get("table_rows")
        size = f"at {rows:,} rows" if isinstance(rows, int) else "at the current table size"
        if not p.get("supported"):
            out.append(f"- {size}: no prediction ({p.get('note') or 'outside the model training data'})")
            continue
        category = getattr(p.get("category"), "value", p.get("category"))
        confidence = max((p.get("probabilities") or {}).values(), default=0.0)
        out.append(f"- {size}: `{category}`, confidence {confidence:.2f}")
    return out or ["- no prediction"]
