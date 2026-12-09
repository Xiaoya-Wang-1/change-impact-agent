"""Dependency map: which views and queries read which table columns.

Node names (all lower case):
    public.address              relation (kind: table | view)
    public.address.phone        column   (kind: column)
    query:revenue_by_category   project SQL file (kind: query)

Edges:
    relation -> its columns     "contains" (weight 0)
    column -> view / query      "uses"     (weight 1, one level deeper)

So downstream("public.address.phone") follows phone -> customer_list ->
customer_list's columns -> any view built on customer_list, and so on.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from cia.lineage.parse import DEFAULT_SCHEMA, Schema, SqlglotError, column_dependencies

OBJECT_KINDS = {"view", "query"}


@dataclass(frozen=True)
class Impact:
    name: str
    kind: str  # view | query
    depth: int  # 1 = reads the changed object directly, 2 = reads something at depth 1, ...


class LineageGraph:
    def __init__(self) -> None:
        self.g = nx.DiGraph()
        self.parse_errors: dict[str, str] = {}

    # ---------- building ----------

    @classmethod
    def build(
        cls,
        schema: Schema,
        views: dict[str, str] | None = None,
        queries: dict[str, str] | None = None,
        view_names: set[str] | None = None,
    ) -> "LineageGraph":
        """Build from plain data, no database needed (handy for tests).

        schema:     {schema: {relation: {column: type}}} for tables AND views
        views:      {"public.customer_list": "SELECT ..."}
        queries:    {"query:revenue_by_category": "SELECT ..."}
        view_names: relations to mark as views (defaults to the keys of `views`)
        """
        views = {k.lower(): v for k, v in (views or {}).items()}
        view_names = {v.lower() for v in (view_names or views.keys())}
        lg = cls()
        for db, relations in schema.items():
            for rel, columns in relations.items():
                name = f"{db}.{rel}".lower()
                lg._add_relation(name, "view" if name in view_names else "table", columns)
        for name, sql in views.items():
            lg._add_reader(name, "view", sql, schema)
        for name, sql in (queries or {}).items():
            lg._add_reader(name.lower(), "query", sql, schema)
        return lg

    @classmethod
    def from_database(cls, conn, queries_dir: str | None = "queries") -> "LineageGraph":
        from cia.lineage.sources import load_catalog, load_queries

        schema, views = load_catalog(conn)
        queries = load_queries(queries_dir) if queries_dir else {}
        return cls.build(schema, views, queries)

    def _add_relation(self, name: str, kind: str, columns) -> None:
        self.g.add_node(name, kind=kind)
        for col in columns:
            col_node = f"{name}.{col}".lower()
            typ = columns.get(col) if isinstance(columns, dict) else None
            self.g.add_node(col_node, kind="column", relation=name, **({"type": typ} if typ else {}))
            self.g.add_edge(name, col_node, rel="contains", weight=0)

    def _add_reader(self, name: str, kind: str, sql: str, schema: Schema) -> None:
        if name not in self.g:
            self.g.add_node(name, kind=kind)
        self.g.nodes[name]["sql"] = sql
        try:
            deps = column_dependencies(sql, schema)
        except SqlglotError as e:
            self.parse_errors[name] = str(e).splitlines()[0]
            return
        for col in deps:
            if col not in self.g:  # column of a relation we don't know about
                self.g.add_node(col, kind="column", relation=col.rsplit(".", 1)[0])
            self.g.add_edge(col, name, rel="uses", weight=1)

    # ---------- querying ----------

    def resolve(self, name: str) -> str:
        """Accept 'address', 'address.phone', 'public.address.phone', 'query:x'."""
        name = name.strip().strip('"').lower()
        for candidate in (name, f"{DEFAULT_SCHEMA}.{name}"):
            if candidate in self.g:
                return candidate
        raise KeyError(f"unknown object: {name}")

    def downstream(self, name: str) -> list[Impact]:
        """Every view/query affected by changing `name` (a relation or a column)."""
        start = self.resolve(name)
        dist = nx.single_source_dijkstra_path_length(self.g, start, weight="weight")
        hits = [
            Impact(node, self.g.nodes[node]["kind"], int(d))
            for node, d in dist.items()
            if node != start and self.g.nodes[node].get("kind") in OBJECT_KINDS
        ]
        return sorted(hits, key=lambda i: (i.depth, i.name))

    def reads(self, name: str) -> set[str]:
        """Columns a view/query reads (its direct dependencies)."""
        node = self.resolve(name)
        return {u for u, _, d in self.g.in_edges(node, data=True) if d.get("rel") == "uses"}

    def edges(self) -> set[tuple[str, str]]:
        """(column, view/query) pairs, e.g. for comparing with pg_depend."""
        return {(u, v) for u, v, d in self.g.edges(data=True) if d.get("rel") == "uses"}

    def objects(self, kind: str | None = None) -> list[str]:
        return sorted(n for n, k in self.g.nodes(data="kind") if kind is None or k == kind)

    def features(self, name: str) -> dict[str, int]:
        """Numbers the ML model can use (Cassandra)."""
        impacts = self.downstream(name)
        return {
            "n_dependents": len(impacts),
            "n_direct_dependents": sum(i.depth == 1 for i in impacts),
            "max_depth": max((i.depth for i in impacts), default=0),
        }
