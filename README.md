# Change Impact Agent

An AI agent that tests a database change on a disposable copy before it goes live, reports
what will actually break and how badly, and suggests a safer way to make the change.
DAMG 6105 capstone.

## Quick start

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/) (running) and
[uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
make setup      # install Python deps, create .env (add your LLM API key there)
make up         # start Postgres with Pagila loaded, on localhost:5433
make check      # should print 15+ tables and 7 views
make bigtable   # optional: 5M-row rental_big table for lock tests
make test       # validate the test set
```

Other commands: `make psql` (SQL shell), `make down`, `make reset` (wipe and reload).
All commands in one place: [docs/commands.md](docs/commands.md).
Connection: `postgresql://postgres:postgres@localhost:5433/pagila` (Postgres 18, Pagila v3.1.0).

Dependency map: `make map` (whole database) or `make map OBJ=address.phone` writes
`outputs/lineage.md` with a Mermaid diagram and a table. It renders on GitHub, and in VS Code
with the "Markdown Preview Mermaid Support" extension (`Cmd+Shift+V`).

**Troubleshooting**
- `No module named 'cia'` on macOS: something marked the `.venv` files hidden and Python skips hidden
  `.pth` files. Add `export UV_NO_EDITABLE=1` to `~/.zshrc` and open a new terminal; uv then installs
  the project as a normal package and reinstalls it whenever `src/` changes.
- 0 tables after `make up`: loading failed on the first start. Run `make reset`.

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
| `src/cia/agent/` | LLM + tools, the four AI jobs, final report | Xiaoya |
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
