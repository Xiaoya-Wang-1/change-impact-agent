"""Find which table columns a SQL query reads, using sqlglot."""

from __future__ import annotations

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.qualify import qualify
from sqlglot.optimizer.scope import traverse_scope

# {schema: {relation: {column: type}}}, the shape sqlglot's optimizer expects
Schema = dict[str, dict[str, dict[str, str]]]

DEFAULT_SCHEMA = "public"


def column_dependencies(sql: str, schema: Schema, dialect: str = "postgres") -> set[str]:
    """Return every `schema.relation.column` the SQL reads.

    Works for joins, aliases, CTEs, subqueries (including correlated ones) and
    `SELECT *` (expanded using `schema`). Columns that can't be resolved to a
    known relation are skipped. A file with several statements is handled too.
    Raises SqlglotError if the SQL can't be parsed.
    """
    deps: set[str] = set()
    for statement in sqlglot.parse(sql, read=dialect):
        if statement is None:
            continue
        tree = qualify(
            statement,
            schema=schema,
            dialect=dialect,
            validate_qualify_columns=False,
            identify=False,
        )
        for scope in traverse_scope(tree):
            for column in scope.columns:
                table = _resolve_source(scope, column.table)
                if table is not None and column.name:
                    db = table.db or DEFAULT_SCHEMA
                    deps.add(f"{db}.{table.name}.{column.name}".lower())
    return deps


def _resolve_source(scope, alias: str) -> exp.Table | None:
    """Walk up from `scope` (for correlated subqueries) to find what `alias` refers to.

    Returns the base table/view, or None when the alias points at a CTE or
    derived table (those columns are picked up when their own scope is visited).
    """
    while scope is not None:
        source = scope.sources.get(alias)
        if source is not None:
            return source if isinstance(source, exp.Table) else None
        scope = scope.parent
    return None


__all__ = ["Schema", "SqlglotError", "column_dependencies", "DEFAULT_SCHEMA"]
