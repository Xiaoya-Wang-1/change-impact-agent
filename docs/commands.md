# Command cheat sheet

Run everything from the project folder:

```bash
cd "path/to/change-impact-agent"
```

Docker Desktop must be running for anything that touches the database.

## First-time setup

| Command | What it does |
|---|---|
| `make setup` | Install Python dependencies, create `.env` from `.env.example` |
| `make up` | Download Pagila (first time only) and start Postgres on `localhost:5433` |
| `make check` | Confirm the database is up: should show 22 tables and 7 views |

## Database

| Command | What it does |
|---|---|
| `make up` | Start the database (data is kept between restarts) |
| `make down` | Stop the database (data is kept) |
| `make reset` | Delete all data and reload Pagila from scratch |
| `make psql` | Open a SQL shell inside the database |
| `make bigtable` | Create `rental_big` (5M rows) for lock tests |
| `make bigtable ROWS=1000000` | Same, with a custom row count |

Connection details (for DBeaver, VS Code, etc.):

| Field | Value |
|---|---|
| Host | `localhost` |
| Port | `5433` (not the default 5432) |
| Database | `pagila` |
| User / Password | `postgres` / `postgres` |
| URL | `postgresql://postgres:postgres@localhost:5433/pagila` |

### Inside `make psql`

| Command | What it does |
|---|---|
| `\dt` | List tables |
| `\dv` | List views |
| `\dm` | List materialized views |
| `\d customer` | Columns of a table |
| `\d+ customer_list` | Columns and SQL definition of a view |
| `SELECT * FROM customer_list LIMIT 5;` | Look at some rows |
| `REFRESH MATERIALIZED VIEW rental_by_category;` | Fill the materialized view (empty after loading) |
| `\l` | List databases (shadow copies show up as `shadow_pagila_...`) |
| `\q` | Quit |

## Dependency map (lineage)

| Command | What it does |
|---|---|
| `make map` | Whole-database overview → `outputs/lineage.md` |
| `make map OBJ=address.phone` | What depends on one column → `outputs/lineage.md` |
| `make map OBJ="address.phone film.rental_rate"` | Several objects at once |
| `uv run cia lineage` | Summary: number of tables, views, queries, dependencies |
| `uv run cia lineage address.phone` | Print what depends on a column (or a table: `customer`) |
| `uv run cia lineage address.phone --mermaid` | Same, plus the Mermaid diagram code |
| `uv run cia lineage --migration change.sql` | Analyze the tables/columns a migration file changes |
| `uv run cia lineage --check` | Compare our parser with Postgres's own records (should print `match`) |

To view `outputs/lineage.md` with the diagram: open it in VS Code and press `Cmd+Shift+V`
(needs the "Markdown Preview Mermaid Support" extension), or view it on GitHub.

On macOS, put `UV_NO_EDITABLE=1` in front of `uv run ...` commands (or set it once, see
Troubleshooting). `make` commands already do this.

## AI agent

Needs `LLM_MODEL` and `GEMINI_API_KEY` in `.env` (see `.env.example`).

| Command | What it does |
|---|---|
| `uv run cia analyze eval/testset/pagila-ex-002.yaml` | Full agent on one case: print the impact report |
| `uv run cia analyze change.sql --md outputs/report.md` | Analyze a migration file, write the report to a file |
| `uv run cia analyze --all` | Every test case → `outputs/agent/<case>.md`, results in `data/results/full_agent.csv` |
| `uv run cia analyze <case> --fake` | Offline: scripted AI reply, no key or quota needed, nothing saved to results |
| `uv run cia analyze <case> --no-cache` | Always call the AI (normally a repeated case reuses `data/llm_cache/`) |
| `make ui` | Demo web page on http://127.0.0.1:8501 (this computer only) |
| `uv run cia runs` | Statistics: status, categories, AI calls, tokens, time, safer-plan pass rate, API requests per day |
| `uv run cia runs --failed` | Only cases that failed / ran out of quota, and safer plans that failed verification |
| `uv run cia runs pagila-ex-001` | Step-by-step timeline of that case's latest run (add `--messages` to see what was sent to the AI) |
| `uv run cia runs --all-runs --day 2026-12-02` | Count every run (not just the latest per case), only that day |

Run logs (every step, and exactly what was sent to the AI): `data/runs/<date>/*.jsonl`.
Free-quota check before a big run: the "API requests per day" lines of `cia runs`.

## Test set and tests

| Command | What it does |
|---|---|
| `make test` | Run all tests |
| `uv run cia testset` | Count test cases per category, how many are verified |
| `cp eval/testset/_TEMPLATE.yaml eval/testset/pagila-xw-001.yaml` | Start a new test case (use your initials) |

## Docker

| Command | What it does |
|---|---|
| `docker compose ps` | Is the database container running? |
| `docker compose logs postgres` | Database logs (look here if loading failed) |
| `docker compose logs -f postgres` | Follow the logs live (`Ctrl+C` to stop) |
| `docker images` | Downloaded images |
| `docker rmi postgres:16` | Remove an image you no longer use |

## Git workflow

| Command | What it does |
|---|---|
| `git switch main && git pull` | Get the latest `main` |
| `git switch -c xiaoya/my-task` | Start a new branch (`<name>/<task>`) |
| `git status` | What changed |
| `git add -A && git commit -m "..."` | Commit your changes |
| `git push -u origin xiaoya/my-task` | Push the branch, then open a PR on GitHub |

## Troubleshooting

| Problem | Fix |
|---|---|
| `make: No rule to make target 'up'` | You're not in the project folder. `cd` into it first |
| `Cannot connect to the Docker daemon` | Open Docker Desktop and wait until it's running |
| `make check` shows 0 tables | Loading failed on the first start. Run `make reset` |
| `No module named 'cia'` (macOS) | Run `echo 'export UV_NO_EDITABLE=1' >> ~/.zshrc`, then open a new terminal |
| `Failed to spawn: cia` | You're not in the project folder |
| DBeaver can't connect | Port must be `5433`, and the container must be running |
