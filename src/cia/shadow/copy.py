"""Disposable database copies using Postgres templates.

    with shadow_db("pagila") as name:
        with connect(name) as conn:
            conn.execute("ALTER TABLE ...")   # safe: only the copy changes
    # copy is dropped here

CREATE DATABASE ... TEMPLATE needs no other open connections to the template,
so close your connections to `pagila` (e.g. `make psql`) before calling this.

STRATEGY FILE_COPY copies the data files directly, which is much faster than the
default (WAL_LOG) for our ~500 MB database with rental_big.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager

from psycopg import sql

from cia.db import connect


@contextmanager
def shadow_db(template: str = "pagila", keep: bool = False) -> Iterator[str]:
    name = f"shadow_{template}_{uuid.uuid4().hex[:8]}"
    with connect("postgres") as admin:
        admin.execute(
            sql.SQL("CREATE DATABASE {} TEMPLATE {} STRATEGY FILE_COPY").format(
                sql.Identifier(name), sql.Identifier(template)
            )
        )
    try:
        yield name
    finally:
        if not keep:
            with connect("postgres") as admin:
                admin.execute(
                    sql.SQL("DROP DATABASE IF EXISTS {} WITH (FORCE)").format(sql.Identifier(name))
                )
