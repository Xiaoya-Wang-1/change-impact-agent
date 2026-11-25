"""Write the dependency map as Markdown (renders on GitHub and in VS Code with a Mermaid extension)."""

from __future__ import annotations

from cia.lineage.diagram import overview_mermaid, to_mermaid
from cia.lineage.graph import LineageGraph
from cia.models import Category


def _short(name: str) -> str:
    return name.removeprefix("public.")


def _via(graph: LineageGraph, target: str, obj: str) -> list[str]:
    """Which columns of `target` the object reads directly (empty for depth > 1)."""
    cols = graph.reads(obj)
    if graph.g.nodes[target]["kind"] == "column":
        return [_short(target)] if target in cols else []
    return sorted(_short(c) for c in cols if graph.g.nodes[c].get("relation") == target)


def _counts_line(graph: LineageGraph) -> str:
    return (f"{len(graph.objects('table'))} tables · {len(graph.objects('view'))} views · "
            f"{len(graph.objects('query'))} project queries · {len(graph.edges())} column dependencies")


def impact_markdown(graph: LineageGraph, targets: list[str], categories: dict[str, Category] | None = None) -> str:
    targets = [graph.resolve(t) for t in targets]
    out = [f"# Dependency impact: {', '.join(_short(t) for t in targets)}", ""]
    out += ["```mermaid", to_mermaid(graph, targets, categories), "```", ""]
    for t in targets:
        f = graph.features(t)
        out += [
            f"## `{_short(t)}`",
            "",
            f"{f['n_dependents']} affected object(s), {f['n_direct_dependents']} direct, max depth {f['max_depth']}.",
            "",
        ]
        impacts = graph.downstream(t)
        if impacts:
            out += ["| Depth | Kind | Object | Reads |", "|---:|---|---|---|"]
            for i in impacts:
                via = ", ".join(_via(graph, t, i.name)) or "(through another view)"
                out.append(f"| {i.depth} | {i.kind} | `{_short(i.name)}` | {via} |")
        else:
            out.append("Nothing in the dependency map reads this object.")
        out.append("")
    return "\n".join(out)


def overview_markdown(graph: LineageGraph) -> str:
    out = ["# Dependency map overview", "", _counts_line(graph), "",
           "```mermaid", overview_mermaid(graph), "```", "",
           "| Kind | Object | Reads from | Columns |", "|---|---|---|---:|"]
    for r in graph.objects("view") + graph.objects("query"):
        sources = sorted({graph.g.nodes[c].get("relation") for c in graph.reads(r)} - {None, r})
        out.append(f"| {graph.g.nodes[r]['kind']} | `{_short(r)}` | "
                   f"{', '.join(_short(s) for s in sources)} | {len(graph.reads(r))} |")
    return "\n".join(out) + "\n"
