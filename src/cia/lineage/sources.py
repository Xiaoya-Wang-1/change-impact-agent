"""Load the inputs for the dependency map from Postgres and from project SQL files."""

from __future__ import annotations

from pathlib import Path

from cia.lineage.parse import Schema

# tables (r), partitioned tables (p), views (v), materialized views (m), foreign tables (f);
# child partitions are left out, everything reads through the parent table
_RELATIONS_SQL = """
SELECT n.nspname, c.relname, c.relkind, a.attname, format_type(a.atttypid, a.atttypmod)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
JOIN pg_attribute a ON a.attrelid = c.oid AND a.attnum > 0 AND NOT a.attisdropped
WHERE n.nspname = ANY(%s)
  AND c.relkind IN ('r', 'p', 'v', 'm', 'f')
  AND NOT c.relispartition
ORDER BY n.nspname, c.relname, a.attnum
"""

_VIEWS_SQL = """
SELECT n.nspname, c.relname, pg_get_viewdef(c.oid, true)
FROM pg_class c
JOIN pg_namespace n ON n.oid = c.relnamespace
WHERE n.nspname = ANY(%s) AND c.relkind IN ('v', 'm')
"""

# Postgres's own record of which columns each view reads. Used to check our parser.
_PG_DEPEND_SQL = """
SELECT DISTINCT
    vn.nspname || '.' || v.relname                       AS view,
    sn.nspname || '.' || s.relname || '.' || a.attname   AS column_name
FROM pg_depend d
JOIN pg_rewrite r   ON d.classid = 'pg_rewrite'::regclass AND d.objid = r.oid
JOIN pg_class v     ON v.oid = r.ev_class
JOIN pg_namespace vn ON vn.oid = v.relnamespace
JOIN pg_class s     ON d.refclassid = 'pg_class'::regclass AND s.oid = d.refobjid
JOIN pg_namespace sn ON sn.oid = s.relnamespace
JOIN pg_attribute a ON a.attrelid = s.oid AND a.attnum = d.refobjsubid
WHERE d.refobjsubid > 0 AND s.oid <> v.oid AND vn.nspname = ANY(%s)
"""


def load_catalog(conn, schemas: tuple[str, ...] = ("public",)) -> tuple[Schema, dict[str, str]]:
    """Return (schema dict for sqlglot, {"public.view_name": view SQL})."""
    schema: Schema = {}
    for nsp, rel, _kind, col, typ in conn.execute(_RELATIONS_SQL, (list(schemas),)):
        schema.setdefault(nsp, {}).setdefault(rel, {})[col] = typ
    views = {
        f"{nsp}.{rel}".lower(): sql
        for nsp, rel, sql in conn.execute(_VIEWS_SQL, (list(schemas),))
    }
    return schema, views


def load_queries(directory: str | Path = "queries") -> dict[str, str]:
    """Project SQL files (reports, dashboards) -> {"query:<path without .sql>": SQL}."""
    root = Path(directory)
    if not root.is_dir():
        return {}
    return {
        "query:" + p.relative_to(root).with_suffix("").as_posix(): p.read_text()
        for p in sorted(root.rglob("*.sql"))
    }


def catalog_dependencies(conn, schemas: tuple[str, ...] = ("public",)) -> set[tuple[str, str]]:
    """(column, view) pairs according to Postgres's pg_depend."""
    return {
        (col.lower(), view.lower())
        for view, col in conn.execute(_PG_DEPEND_SQL, (list(schemas),))
    }
