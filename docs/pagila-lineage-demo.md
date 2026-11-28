# Pagila lineage demo

The repository setup script pins Pagila to `pagila-v3.1.0`. Start the project with Docker running.

```sh
make setup
make up
make check
uv run cia lineage --check
uv run cia testset
```

## Rename a column used by the inventory report

Case `eval/testset/pagila-ay-002.yaml` proposes renaming
`film.replacement_cost` to `replacement_cost_new`.

```sh
uv run cia lineage film.replacement_cost
uv run cia baseline eval/testset/pagila-ay-002.yaml \
  --safer-plan 'Add and backfill the new column while keeping the old column synchronized. Update dependent queries and verify their results before removing the old column.' \
  --md outputs/pagila-ay-002.md
```

The inventory query appears at depth 1. The baseline predicts `hard_break`
with a score of 100/100, and the report marks that query red. Both commands
read the database schema and leave the proposed rename unapplied.

In a Pagila shadow database, run the original
`queries/inventory_replacement_value.sql` before and after the migration.
The original query succeeds before the rename and returns PostgreSQL error
`42703` afterward because it still reads `f.replacement_cost`.
Roll back the migration or reset the shadow copy after the demo.

The two lock cases require the `rental_big` fixture in the shadow database.
Run the DDL inside an open transaction in one connection. In a second
connection use a short `lock_timeout` and try an update for case 007 or a
select for case 008. The timeout confirms the lock conflict. Roll back both
transactions. This check does not measure production lock duration.
