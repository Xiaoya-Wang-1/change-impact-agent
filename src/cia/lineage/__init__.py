"""Dependency map and diagrams.  Owner: Aitong Yi

Done (v1):
- parse.column_dependencies(): sqlglot, column-level, handles joins / aliases / CTEs / subqueries / SELECT *
- LineageGraph: views from pg_views + project SQL in queries/, downstream(), features()
- changes.changed_objects(): which table/column a migration touches
- diagram.to_mermaid(): simple and color-coded diagrams
- sources.catalog_dependencies(): pg_depend, to check the parser (`cia lineage --check`)

TODO
- run --check against the real Pagila and fix any mismatches
- column-precise propagation through views (today: any column of a view counts as affected)
- SQL embedded in Python files (one of the agent's "messy code" jobs)
"""

from cia.lineage.changes import ChangedObject, changed_objects
from cia.lineage.diagram import to_mermaid
from cia.lineage.graph import Impact, LineageGraph
from cia.lineage.parse import column_dependencies

__all__ = [
    "ChangedObject",
    "Impact",
    "LineageGraph",
    "changed_objects",
    "column_dependencies",
    "to_mermaid",
]
