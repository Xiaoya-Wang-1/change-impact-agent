# Change Impact Agent

An AI agent that tests a database change on a disposable copy before it goes live, reports
what will actually break and how badly, and suggests a safer way to make the change.
DAMG 6105 capstone.

## Quick start

You need Docker with Compose v2 (Docker Desktop or a running Colima Docker context on macOS),
[uv](https://docs.astral.sh/uv/getting-started/installation/), Python 3.11 or newer, GNU Make,
Bash and curl. Python 3.13 was used for the evaluation. The Python dependencies, test group
and optional Streamlit group are listed in [pyproject.toml](pyproject.toml).
[uv.lock](uv.lock) pins the full Python dependency tree. [requirements.txt](requirements.txt) lists the same dependencies for pip.

```bash
make setup      # install Python deps, create .env (add your LLM API key there)
make up         # start Postgres with Pagila loaded, on localhost:5433
make check      # should print 22 tables and 7 views (23 after make bigtable)
make bigtable   # required for lock cases and the held-out evaluation
make test       # unit and database tests
```

Other commands: `make psql` (SQL shell), `make down`, `make reset` (wipe and reload).
All commands in one place: [docs/commands.md](docs/commands.md).
Connection: `postgresql://postgres:postgres@localhost:5433/pagila` (Postgres 18, Pagila v3.1.0).

## Train and evaluate

The repository includes the team's training data in `data/training.csv` (703 generated
changes on Pagila). Train the model from it. Training writes `data/model.joblib`, which is not
committed, so run it once after cloning.

```bash
uv run cia train
uv run cia shadow eval/testset/pagila-cw-009.yaml
uv run cia analyze eval/testset/pagila-cw-005.yaml --fake
```

To rebuild the training data, run `uv run cia generate --out data/training-new.csv` and train
with `uv run cia train --input data/training-new.csv`. The run takes a long time, because each
change gets its own shadow test. Without `--out` it overwrites the committed file. Lock timings
depend on the machine, so a few labels can differ from the committed snapshot.

The last command checks the full local pipeline with a scripted reply. For the live Gemini
comparison, set `LLM_MODEL=gemini-3.1-flash-lite` and your `GEMINI_API_KEY` in the local
`.env`. Use the same provider and model for the chatbot and full agent.

```bash
uv run python eval/run.py
uv run python eval/score.py
```

The runner saves per-case records in `data/results/evaluation/`. The scorer writes
`outputs/results.csv`, case and category breakdowns, and the offline triage estimate.
See [the evaluation notes](docs/evaluation.md) for the results, the lock-risk example and
the commands to replay the reference scores.

Dependency map: `make map` (whole database) or `make map OBJ=address.phone` writes
`outputs/lineage.md` with a Mermaid diagram and a table. It renders on GitHub, and in VS Code
with the "Markdown Preview Mermaid Support" extension (`Cmd+Shift+V`).

**Troubleshooting**
- `No module named 'cia'` on macOS: something marked the `.venv` files hidden and Python skips hidden
  `.pth` files. Add `export UV_NO_EDITABLE=1` to `~/.zshrc` and open a new terminal; uv then installs
  the project as a normal package and reinstalls it whenever `src/` changes.
- 0 tables after `make up`: loading failed on the first start. Run `make reset`.

## Run the agent

The agent is a fixed pipeline. The code parses the migration, finds what depends on it, gets
the ML prediction and runs the change on a shadow copy. Then one LLM call explains these facts
and writes a safer plan. The category always comes from the shadow test, never from the LLM or
the ML model. The LLM sees only metadata, never row data, and never runs SQL itself.

The first phase of the safer plan is checked before it is run. Only `ALTER TABLE`,
`CREATE INDEX`, `CREATE VIEW` and `COMMENT ON` are allowed, and functions that can read files
or open connections (`pg_*`, `lo_*`, `dblink`, ...) are rejected. The plan then runs on a shadow
copy inside a transaction that is always rolled back. If it breaks or changes anything, the LLM
gets the result and can revise the plan, at most twice.

```bash
uv run cia analyze eval/testset/pagila-ex-002.yaml           # one test case
uv run cia analyze my-change.sql --md outputs/report.md      # your own migration file
uv run cia analyze --all                                     # every case, reports in outputs/agent/
uv run cia runs                                              # statistics from the run logs
make ui                                                      # demo UI on http://127.0.0.1:8501
```

- **LLM settings** are in `.env`: `LLM_PROVIDER` (default `gemini`), `LLM_MODEL` and the
  provider's API key. `--fake` uses a scripted reply and needs no key.
- **Cache**: replies are saved in `data/llm_cache/`. The same facts reuse the saved reply, so
  a rerun costs no API call. `--no-cache` always calls the LLM. A change to the prompt makes
  the old replies unused.
- **Run logs**: every run writes its steps, AI calls, tokens and time to `data/runs/<day>/`.
  `cia runs` and the UI's Runs page summarize them.
- **Demo UI**: Analysis shows the report, the dependency diagram, exactly what the AI saw and
  the Markdown report. Database map shows the whole schema, or only what the change reaches,
  colored by the result.

## Team

| # | Member | Area | Initials (test case files / branches) |
|---|---|---|---|
| 1 | Aitong Yi | Dependency map, diagrams, demo | `ay` |
| 2 | Sagar Mittal | Safe testing and training data | `sm` |
| 3 | Xiaoya Wang | AI agent | `xw` |
| 4 | Cassandra Wang | Machine learning and evaluation | `cw` |

## Layout

| Path | What | Owner |
|---|---|---|
| `src/cia/models.py` | **Shared data contract**: `Category`, `TestCase`, `Finding`, `ImpactReport` | everyone (discuss before changing) |
| `src/cia/lineage/` | sqlglot + networkx dependency map, Mermaid diagram, `lineage_only` baseline | Aitong |
| `src/cia/shadow/` | shadow DB copies, before/after query diffs, lock timing, training-data generator | Sagar |
| `src/cia/agent/` | fixed pipeline + one LLM call, LLM adapters, cache, run logs, safer-plan check | Xiaoya |
| `app/` | Streamlit demo UI (`make ui`): analysis, database map, run statistics | Xiaoya |
| `src/cia/ml/` | features + random forest risk model | Cassandra |
| `src/cia/baselines/` | `chatbot`, `rules_only` (Cassandra), `lineage_only` (Aitong) | Cassandra / Aitong |
| `src/cia/report/` | Markdown + Mermaid report | Aitong + Xiaoya |
| `eval/testset/` | hand-written test changes with known answers (10 each) | everyone |
| `eval/score.py` | scoring all approaches into one results table | Cassandra |

Every approach returns an `ImpactReport`, so the scorer can compare them the same way.

## Test cases

Copy `eval/testset/_TEMPLATE.yaml` to `pagila-<initials>-<nnn>.yaml`. Categories:

- `hard_break`: errors right away (e.g. dropping a column a view uses)
- `silent_change`: no error, but data or results change (e.g. numeric -> integer rounds values)
- `lock_risk`: the table freezes or slows (e.g. CHECK constraint on `rental_big`)
- `safe`: connected, but nothing breaks

Note: Postgres refuses `ALTER COLUMN ... TYPE` on any column a view uses, even widening.
So type changes on view columns are `hard_break`; silent/safe type changes need columns no view uses.

Run it on a shadow copy before setting `verified: true`. `pagila-ex-00{1..4}` are examples.
