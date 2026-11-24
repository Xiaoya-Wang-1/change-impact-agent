ROWS ?= 5000000
PSQL = docker compose exec -T postgres psql -U postgres -d pagila

.PHONY: setup up down reset psql bigtable check test

## One-time: install Python deps and create .env
setup:
	uv sync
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

test:
	uv run pytest -q
