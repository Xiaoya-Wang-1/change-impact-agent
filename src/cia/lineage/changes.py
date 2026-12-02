"""Work out which table / column a migration touches.

Regex based on purpose: migrations are short DDL statements, and sqlglot's
support for ALTER TABLE variants is patchy. Covers the common cases in our test set.

Data changes count too: UPDATE targets the columns it SETs; DELETE, INSERT and TRUNCATE
target the whole table (every reader of the table sees different rows).
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from cia.lineage.parse import DEFAULT_SCHEMA

_IDENT = r'"?[\w$]+"?(?:\."?[\w$]+"?)?'


@dataclass(frozen=True)
class ChangedObject:
    target: str  # "public.address.phone" (column) or "public.address" (table)
    action: str  # drop_column | alter_column | rename_column | add_column | add_constraint | drop_table |
    #             rename_table | create_index | alter_table | update_column | delete_rows | insert_rows | truncate


def _clean(name: str) -> str:
    name = name.replace('"', "").lower()
    return name if "." in name else f"{DEFAULT_SCHEMA}.{name}"


def _split_statements(sql: str) -> list[str]:
    sql = re.sub(r"--[^\n]*", "", sql)
    return [s.strip() for s in sql.split(";") if s.strip()]


def _split_clauses(body: str) -> list[str]:
    """Split 'DROP COLUMN a, ALTER COLUMN b TYPE numeric(10,2)' on top-level commas."""
    parts, depth, cur = [], 0, []
    for ch in body:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return [p.strip() for p in parts if p.strip()]


_ALTER_TABLE = re.compile(
    rf"^ALTER\s+TABLE\s+(?:IF\s+EXISTS\s+)?(?:ONLY\s+)?({_IDENT})\s+(.*)$", re.I | re.S
)
_CLAUSES = [
    (re.compile(r"^DROP\s+(?:COLUMN\s+)?(?:IF\s+EXISTS\s+)?(?!CONSTRAINT\b)(\"?[\w$]+\"?)", re.I), "drop_column"),
    (re.compile(r"^ALTER\s+(?:COLUMN\s+)?(?!CONSTRAINT\b)(\"?[\w$]+\"?)", re.I), "alter_column"),
    (re.compile(r"^RENAME\s+(?:COLUMN\s+)?(?!TO\b|CONSTRAINT\b)(\"?[\w$]+\"?)\s+TO\b", re.I), "rename_column"),
]
_TABLE_CLAUSES = [
    (re.compile(r"^RENAME\s+TO\b", re.I), "rename_table"),
    (re.compile(r"^ADD\s+CONSTRAINT\b|^ADD\s+(?:PRIMARY|UNIQUE|CHECK|FOREIGN)\b", re.I), "add_constraint"),
    (re.compile(r"^ADD\b", re.I), "add_column"),
]
_DROP = re.compile(rf"^DROP\s+(TABLE|VIEW|MATERIALIZED\s+VIEW)\s+(?:IF\s+EXISTS\s+)?({_IDENT})", re.I)
_INDEX = re.compile(rf"^CREATE\s+(?:UNIQUE\s+)?INDEX\b.*?\bON\s+(?:ONLY\s+)?({_IDENT})", re.I | re.S)
# UPDATE [ONLY] table [[AS] alias] SET ... [FROM ... | WHERE ... | RETURNING ...]
_UPDATE = re.compile(
    rf"^UPDATE\s+(?:ONLY\s+)?({_IDENT})(?:\s+(?:AS\s+)?(?!SET\b)\"?[\w$]+\"?)?\s+SET\s+(.*?)"
    r"(?:\s+(?:FROM|WHERE|RETURNING)\b.*)?$", re.I | re.S)
_DELETE = re.compile(rf"^DELETE\s+FROM\s+(?:ONLY\s+)?({_IDENT})", re.I)
_INSERT = re.compile(rf"^INSERT\s+INTO\s+({_IDENT})", re.I)
_TRUNCATE = re.compile(r"^TRUNCATE\s+(?:TABLE\s+)?(.*?)(?:\s+(?:RESTART|CONTINUE|CASCADE|RESTRICT)\b.*)?$", re.I | re.S)


def changed_objects(migration: str) -> list[ChangedObject]:
    found: list[ChangedObject] = []
    for stmt in _split_statements(migration):
        if m := _ALTER_TABLE.match(stmt):
            table = _clean(m.group(1))
            for clause in _split_clauses(m.group(2)):
                found.append(_classify_clause(table, clause))
        elif m := _DROP.match(stmt):
            found.append(ChangedObject(_clean(m.group(2)), "drop_table"))
        elif m := _INDEX.match(stmt):
            found.append(ChangedObject(_clean(m.group(1)), "create_index"))
        elif m := _UPDATE.match(stmt):
            table = _clean(m.group(1))
            columns = _set_columns(m.group(2))
            found += [ChangedObject(f"{table}.{c}", "update_column") for c in columns] or \
                     [ChangedObject(table, "update_column")]
        elif m := _DELETE.match(stmt):
            found.append(ChangedObject(_clean(m.group(1)), "delete_rows"))
        elif m := _INSERT.match(stmt):
            found.append(ChangedObject(_clean(m.group(1)), "insert_rows"))
        elif m := _TRUNCATE.match(stmt):
            for name in m.group(1).split(","):
                name = re.sub(r"^\s*ONLY\s+", "", name, flags=re.I).strip().rstrip("*").strip()
                if re.fullmatch(_IDENT, name):
                    found.append(ChangedObject(_clean(name), "truncate"))
    return list(dict.fromkeys(found))  # dedupe, keep order


def _set_columns(set_list: str) -> list[str]:
    """Column names on the left of each assignment: 'a = 1, b = f(x, y)' or '(a, b) = (1, 2)'."""
    columns = []
    for part in _split_clauses(set_list):
        left = part.split("=", 1)[0].strip()
        names = left.strip("()").split(",") if left.startswith("(") else [left]
        for n in names:
            n = n.strip().replace('"', "").lower()
            if re.fullmatch(r"[\w$]+", n):
                columns.append(n)
    return columns


def _classify_clause(table: str, clause: str) -> ChangedObject:
    for pattern, action in _TABLE_CLAUSES:
        if pattern.match(clause):
            return ChangedObject(table, action)
    for pattern, action in _CLAUSES:
        if m := pattern.match(clause):
            return ChangedObject(f"{table}.{m.group(1).replace(chr(34), '').lower()}", action)
    return ChangedObject(table, "alter_table")
