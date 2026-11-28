#!/usr/bin/env bash
# Downloads the Pagila sample database (PostgreSQL license) into db/init/.
# Postgres loads these files automatically the first time the container starts.
set -euo pipefail

# Pinned: newer Pagila (v4+) needs Postgres 18 plus the pgvector extension,
# and master keeps changing, so everyone would get a different schema.
PAGILA_VERSION="pagila-v3.1.0"
BASE="https://raw.githubusercontent.com/devrimgunduz/pagila/$PAGILA_VERSION"
DIR="$(cd "$(dirname "$0")/.." && pwd)/db/init"
mkdir -p "$DIR"

fetch() {
  local src="$1" dest="$DIR/$2"
  if [[ -s "$dest" ]]; then
    echo "ok   $2 (already downloaded)"
  else
    echo "get  $2"
    curl -fsSL "$BASE/$src" -o "$dest.tmp" && mv "$dest.tmp" "$dest"
  fi
}

fetch pagila-schema.sql 01_pagila_schema.sql
fetch pagila-data.sql   02_pagila_data.sql
