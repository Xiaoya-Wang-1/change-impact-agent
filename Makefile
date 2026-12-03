ROWS ?= 5000000
OBJ ?=
PSQL = docker compose exec -T postgres psql -U postgres -d pagila
# install the project as a normal package, see "Troubleshooting" in the README
export UV_NO_EDITABLE = 1

.PHONY: setup up down reset psql bigtable check test map ui

## One-time: install Python deps and create .env
setup:
	uv sync --locked
	@test -f .env || (cp .env.example .env && echo "created .env, add your LLM API key")

## Start Postgres with Pagila loaded (downloads Pagila the first time)
up:
	bash scripts/fetch_pagila.sh
	docker compose up -d --wait
	@echo "Postgres ready on localhost:5433 (db: pagila, user/pass: postgres)"

down:
	docker compose down

## Wipe the database volume and reload Pagila from scratch
reset:
	docker compose down -v
	$(MAKE) up

psql:
	docker compose exec postgres psql -U postgres -d pagila

## Create rental_big (default 5M rows) for lock tests
bigtable:
	$(PSQL) -v rows=$(ROWS) -f /scripts/make_big_table.sql

check:
	uv run cia check

## Dependency map as Markdown: `make map` (whole database) or `make map OBJ=address.phone`
map:
	uv run cia lineage $(OBJ) --md outputs/lineage.md

test:
	uv run pytest -q

## Demo UI on http://127.0.0.1:8501 (local only; needs `make up`)
ui:
	uv run --group ui streamlit run app/streamlit_app.py
