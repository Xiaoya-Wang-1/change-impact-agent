"""Mermaid diagram of what a change affects, colored by impact category."""

from __future__ import annotations

import re

from cia.lineage.graph import LineageGraph
from cia.models import Category

COLORS = {
    Category.HARD_BREAK: "#e5484d",  # red
    Category.SILENT_CHANGE: "#f5a524",  # orange
    Category.LOCK_RISK: "#8e4ec6",  # purple
    Category.SAFE: "#30a46c",  # green
}


def _node_id(name: str) -> str:
    return re.sub(r"\W", "_", name)


def _label(name: str) -> str:
    if name.startswith("query:"):  # a project SQL file, not a database object
        return f"queries/{name.removeprefix('query:')}.sql"
    return name.removeprefix("public.")


def to_mermaid(
    graph: LineageGraph,
    changed: str | list[str],
    categories: dict[str, Category] | None = None,
) -> str:
    """Mermaid flowchart: changed object(s) -> affected views/queries.

    Without `categories` every node is uncolored (the early "simple" version).
    Pass {object_name: Category} to color it for the report.
    """
    starts = [graph.resolve(c) for c in ([changed] if isinstance(changed, str) else changed)]
    affected = {i.name for s in starts for i in graph.downstream(s)}
    shown = set(starts) | affected
    categories = {k.lower(): v for k, v in (categories or {}).items()}

    lines = ["flowchart LR"]
    for s in starts:
        lines.append(f'  {_node_id(s)}[["{_label(s)}"]]')
    for name in sorted(affected):
        shape = ("[(", ")]") if graph.g.nodes[name]["kind"] == "query" else ("[", "]")
        lines.append(f'  {_node_id(name)}{shape[0]}"{_label(name)}"{shape[1]}')

    for target in sorted(affected):
        sources = set()
        for col in graph.reads(target):
            if col in starts:
                sources.add(col)
            elif (owner := graph.g.nodes[col].get("relation")) in shown:
                sources.add(owner)
        for src in sorted(sources):
            lines.append(f"  {_node_id(src)} --> {_node_id(target)}")

    lines.append("  classDef changed fill:#eeeeee,stroke:#555,stroke-width:2px")
    lines += [f"  classDef {c.value} fill:{color},color:#fff,stroke:{color}" for c, color in COLORS.items()]
    lines.append(f"  class {','.join(_node_id(s) for s in starts)} changed")
    for cat in COLORS:
        members = [_node_id(n) for n in sorted(affected) if categories.get(n) == cat]
        if members:
            lines.append(f"  class {','.join(members)} {cat.value}")
    return "\n".join(lines)


def overview_mermaid(graph: LineageGraph) -> str:
    """Whole dependency map at table level: table/view -> view/query that reads it.

    Columns are collapsed so the picture stays readable; tables nobody reads are left out.
    """
    edges: set[tuple[str, str]] = set()
    for col, reader in graph.edges():
        owner = graph.g.nodes[col].get("relation")
        if owner and owner != reader:
            edges.add((owner, reader))
    nodes = sorted({n for e in edges for n in e})

    lines = ["flowchart LR"]
    for n in nodes:
        kind = graph.g.nodes[n].get("kind", "table") if n in graph.g else "table"
        shape = {"query": ('[("', '")]'), "view": ('["', '"]')}.get(kind, ('[/"', '"/]'))
        lines.append(f"  {_node_id(n)}{shape[0]}{_label(n)}{shape[1]}")
    for src, dst in sorted(edges):
        lines.append(f"  {_node_id(src)} --> {_node_id(dst)}")
    lines += [
        "  classDef table fill:#f1f3f5,stroke:#868e96,color:#212529",
        "  classDef view fill:#e7f0ff,stroke:#3b6fd8,color:#1c3d7a",
        "  classDef query fill:#fff4e0,stroke:#d68a00,color:#7a4b00",
    ]
    for kind in ("table", "view", "query"):
        members = [_node_id(n) for n in nodes if graph.g.nodes[n].get("kind", "table") == kind]
        if members:
            lines.append(f"  class {','.join(members)} {kind}")
    return "\n".join(lines)
