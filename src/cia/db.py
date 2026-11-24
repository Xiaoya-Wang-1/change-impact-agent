"""Database connection helpers (reads settings from .env)."""

from __future__ import annotations

import os

import psycopg
from dotenv import load_dotenv

load_dotenv()


def conninfo(dbname: str | None = None) -> str:
    return psycopg.conninfo.make_conninfo(
        host=os.getenv("PGHOST", "localhost"),
        port=os.getenv("PGPORT", "5433"),
        user=os.getenv("PGUSER", "postgres"),
        password=os.getenv("PGPASSWORD", "postgres"),
        dbname=dbname or os.getenv("PGDATABASE", "pagila"),
    )


def connect(dbname: str | None = None, autocommit: bool = True) -> psycopg.Connection:
    return psycopg.connect(conninfo(dbname), autocommit=autocommit)
