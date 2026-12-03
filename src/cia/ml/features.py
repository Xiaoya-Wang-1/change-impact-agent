"""Describe single-column DDL using the same change types as the generator."""

from __future__ import annotations

import json
from dataclasses import replace

import sqlglot
from psycopg import sql
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.normalize_identifiers import normalize_identifiers

from cia.lineage import LineageGraph
from cia.shadow.generate import Change, change_features, column_metadata

TEXT_FEATURES = ("change_type", "from_type", "to_type", "from_family", "to_family")
INT_FEATURES = (
    "table_rows", "column_nullable", "column_has_default", "in_primary_key",
    "in_foreign_key", "n_dependents", "n_direct_dependents", "max_depth",
)
TYPE_NAMES = {
    "int": "integer", "decimal": "numeric", "varchar": "character varying",
    "char": "character", "timestamp": "timestamp", "timestamptz": "timestamp",
}


def model_features(row: dict) -> dict[str, str | int]:
    features = {name: row[name] for name in TEXT_FEATURES}
    for name in INT_FEATURES:
        value = row[name]
        # A new column has no pre-migration nullable/default flags.
        features[name] = -1 if value == "" and name in ("column_nullable", "column_has_default") else int(value)
    return features


def statements(migration: str) -> list[exp.Expr]:
    return [
        normalize_identifiers(stmt, dialect="postgres")
        for stmt in sqlglot.parse(migration, read="postgres")
        if stmt is not None
    ]


def migration_key(migration: str) -> str:
    """Match the SQL structure, ignoring names of new objects."""
    try:
        parsed = statements(migration)
    except SqlglotError:
        return migration.strip()
    for stmt in parsed:
        for table in stmt.find_all(exp.Table):
            if table.db == "public":
                table.set("db", None)
        for index in stmt.find_all(exp.Index):
            index.set("this", exp.to_identifier("index_name"))
        for constraint in stmt.find_all(exp.Constraint):
            if any(isinstance(item, exp.CheckColumnConstraint) for item in constraint.expressions):
                constraint.set("this", exp.to_identifier("check_name"))
        if isinstance(stmt, exp.Alter):
            for action in stmt.args.get("actions") or []:
                if isinstance(action, exp.RenameColumn):
                    action.set("to", exp.column("new_column"))
                elif isinstance(action, exp.ColumnDef):
                    action.set("this", exp.to_identifier("new_column"))
    # Keep the parsed operation and literals, with no comments or source positions.
    # Rendering back to SQL can lose ALTER COLUMN's SET/DROP NOT NULL distinction.
    keys = [
        [{key: value for key, value in part.items() if key not in {"m", "o"}} for part in stmt.dump()]
        for stmt in parsed
    ]
    return json.dumps(keys, sort_keys=True, separators=(",", ":"))


def _type_name(dtype: exp.DataType) -> str:
    rendered = dtype.sql(dialect="postgres").lower().replace(", ", ",")
    name, paren, params = rendered.partition("(")
    normalized = TYPE_NAMES.get(name, name) + paren + params
    if name == "timestamp":
        return normalized + " without time zone"
    if name == "timestamptz":
        return normalized + " with time zone"
    return normalized


def _default_kind(action: exp.ColumnDef) -> str | None:
    constraints = action.args.get("constraints") or []
    if not constraints:
        return "add_column"
    if len(constraints) != 1:
        return None
    constraint = constraints[0].args.get("kind")
    if not isinstance(constraint, exp.DefaultColumnConstraint):
        return None
    value = constraint.this
    if isinstance(value, (exp.Literal, exp.Boolean, exp.Null, exp.CurrentTimestamp, exp.CurrentDate)):
        return "add_column_default"
    if isinstance(value, (exp.Rand, exp.Uuid)) or (
        isinstance(value, exp.Anonymous) and value.name.lower() == "clock_timestamp"
    ):
        return "add_column_volatile_default"
    return None


def _alter_features(stmt: exp.Alter) -> tuple[str, str, str] | None:
    actions = stmt.args.get("actions") or []
    if stmt.kind != "TABLE" or stmt.args.get("only") or len(actions) != 1:
        return None
    action = actions[0]
    if isinstance(action, exp.RenameColumn):
        return "rename_column", action.this.name, ""
    if isinstance(action, exp.Drop) and action.kind == "COLUMN" and not action.args.get("cascade"):
        columns = action.args.get("tables") or []
        if len(columns) == 1:
            return "drop_column", columns[0].name, ""
    if isinstance(action, exp.AlterColumn):
        dtype = action.args.get("dtype")
        if isinstance(dtype, exp.DataType) and not (action.args.get("using") or action.args.get("collate")):
            return "alter_type", action.this.name, _type_name(dtype)
        if action.args.get("allow_null") is False:
            return "set_not_null", action.this.name, ""
    if isinstance(action, exp.ColumnDef) and isinstance(action.kind, exp.DataType):
        if kind := _default_kind(action):
            return kind, "", _type_name(action.kind)
    if isinstance(action, exp.AddConstraint):
        checks = list(action.find_all(exp.CheckColumnConstraint))
        if len(checks) == 1:
            columns = {col.name for col in checks[0].find_all(exp.Column)}
            if len(columns) == 1:
                kind = "add_check_not_valid" if stmt.args.get("not_valid") else "add_check"
                return kind, columns.pop(), ""
    return None


def _index_features(stmt: exp.Create) -> tuple[str, str, str] | None:
    index = stmt.this
    if not isinstance(index, exp.Index) or stmt.args.get("concurrently") or stmt.args.get("unique"):
        return None
    params = index.args.get("params")
    if params is None or any(value for key, value in params.args.items() if key not in {"columns", "using"}):
        return None
    using = params.args.get("using")
    cols = params.args.get("columns") or []
    if (using is None or using.name.lower() == "btree") and len(cols) == 1 and isinstance(cols[0].this, exp.Column):
        return "create_index", cols[0].this.name, ""
    return None


def parse_change(migration: str) -> Change | None:
    try:
        parsed = statements(migration)
    except SqlglotError:
        return None
    if len(parsed) != 1:
        return None
    stmt = parsed[0]
    if isinstance(stmt, exp.Alter):
        table, details = stmt.this, _alter_features(stmt)
    elif isinstance(stmt, exp.Create) and isinstance(stmt.this, exp.Index):
        table, details = stmt.this.args.get("table"), _index_features(stmt)
    else:
        return None
    if not details or not isinstance(table, exp.Table) or table.catalog or table.db not in {"", "public"}:
        return None
    kind, column, target_type = details
    return Change("", kind, table.name, column, "", target_type, migration)


def database_features(conn, change: Change, rows: int | None, graph: LineageGraph | None,
                      queries_dir: str | None) -> dict | None:
    columns = {col.name: col for col in column_metadata(conn) if col.table == change.table}
    column = columns.get(change.column)
    if not columns or (change.column and column is None):
        return None
    if column:
        to_type = change.to_type
        if change.change_type in {"rename_column", "set_not_null", "create_index", "add_check", "add_check_not_valid"}:
            to_type = column.type
        change = replace(change, from_type=column.type, to_type=to_type)
    if rows is None:
        rows = conn.execute(
            "SELECT reltuples::bigint FROM pg_class WHERE oid = to_regclass(%s)",
            (sql.Identifier("public", change.table).as_string(conn),),
        ).fetchone()[0]
        if rows < 0:
            # Newly loaded tables may not have planner statistics yet.
            rows = conn.execute(sql.SQL("SELECT count(*) FROM {}").format(
                sql.Identifier("public", change.table))).fetchone()[0]
    graph = graph if graph is not None else LineageGraph.from_database(conn, queries_dir=queries_dir)
    return model_features(change_features(change, column, rows, graph))
