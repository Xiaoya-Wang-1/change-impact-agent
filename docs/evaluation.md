# Risk model and evaluation

The benchmark asks whether the system can identify a migration's impact before deployment,
and whether the full agent can give a developer a safer first step with evidence from a
shadow database. The hand-written cases supply the expected outcomes. The comparison covers
Pagila and the SQL reports in this repository.

## Train on generated changes

`uv run cia train` reads `data/training.csv` and writes `data/model.joblib` plus
`data/model.json`. The JSON records the seed, class counts and excluded rows.
Pass `--input` to use a different generated CSV and `--testset` to use a different held-out
directory. Train again if the test set changes. The model and input CSV are local artifacts.

The random forest uses a fixed seed and balanced class weights. Its input is the change type,
types and type families, table size, column nullability, default and key flags, and lineage
counts and depth. The shadow outcome supplies the label. The model extracts pre-migration
metadata from Postgres and never reads a post-migration outcome to make a prediction.
It ignores table and column names as predictors. Training excludes failed shadow runs and
generated SQL that overlaps with a hand-written case. Normalization handles spelling,
formatting, the default schema and names for new indexes, CHECK constraints and columns. Similar SQL
outside these equivalences can still share patterns with the training templates.

`cia.ml.predict(sql, table_rows=None)` returns a category, four class scores and a
`supported` flag. It covers the generator's single-change DDL, including supported
single-column indexes and CHECK constraints. DML, multistep changes and unfamiliar forms
can return `supported=False`. The row-count override lets the agent ask how the model
responds to a larger table. The scores are uncalibrated. All lock-risk labels in the supplied
snapshot came from the five-million-row `rental_big` table. A fifty-million-row prediction
is a scenario to flag for investigation. The meaning of `safe` follows the shadow runner's
checks. For example, an unused column can be dropped without changing a monitored query,
even though the original values are lost.

## Run the comparison

Start from a clean Pagila database with `make up` and `make bigtable`. The 44 checked-in
cases cover four categories, with 11 cases per category. Each method gets the same SQL
and is scored against the same expected label. The expected label and author notes are
available to the scorer only.

| Method | Information available |
| --- | --- |
| `lineage_only` | The dependency graph and the SQL change |
| `rules_only` | The recorded outcomes of the shadow test |
| `ml_only` | The trained model and pre-migration metadata |
| `chatbot` | The migration SQL and schema names and types |
| `full_agent` | Lineage, model predictions, shadow findings and LLM reasoning and plan checks |

The runner uses one disposable copy per batch for shadow tests. The migration and any
proposed first phase run in rolled-back transactions. Close interactive connections to
Pagila before copying it. Keep the 100 ms default lock cutoff for this benchmark.
The precise execution time can vary with hardware and load.

Run a smaller batch or the three methods that work without an API key:

```bash
uv run python eval/run.py --out data/results/smoke --case pagila-cw-004 --case pagila-cw-009

uv run python eval/run.py --approach lineage_only --approach rules_only --approach ml_only
uv run python eval/run.py --resume
uv run python eval/score.py
```

Use `--resume` to fill in missing results and retry unsuccessful cases with the same
test set, model and settings. Successful and unsupported rows are reused. Use a
fresh `--out` directory for a new run. The first seven columns agree with the team's
`full_agent.csv`. The runner adds `p_safe` for the ML-only experiment. API errors or
incomplete runs are saved as such and cause the runner to exit nonzero. The scorer
can still read the available records.

## Read the results

- **Risk detection** divides the number of expected non-safe cases predicted as any
  risk by the number of expected non-safe cases. **False alarms** divide the number
  of expected safe cases predicted as any risk by the number of expected safe cases.
  The summary separately reports safe cases left unclassified.
- **Category accuracy** uses exact matches over all held-out cases. Failed, incomplete,
  unsupported and missing results count as incorrect. The per-category CSV shows
  each confusion-matrix cell, per-class recall and the unclassified count.
- **Plan pass rate** uses passed plans divided by plans with a recorded pass or fail.
  Plan coverage shows how many expected risky cases received either verdict. This
  tests the proposed first phase on Pagila. Later backfills, rollout steps and final
  migration equivalence need separate validation.
- **Triage** is an offline simulation. A case would be skipped only if the ML-only
  model supports it, predicts `safe`, and gives `safe` a score of at least 0.90.
  On cases with a measured rules-only duration, the script totals time that would
  be saved and lists the expected risky cases that would be missed. The timing
  window is the entire per-case shadow check, excluding the initial database copy.
  The full agent runs the shadow check on every migration it analyzes.

The full agent uses the shadow category as its final classification, so rules-only
and the full agent can have similar classification scores. The full agent also
explains the observed behavior and tests the proposed first phase. For the demo,
`pagila-cw-004` shows a successful SQL statement that changes downstream results.
`pagila-cw-007` and `pagila-cw-009` show the difference between staging a CHECK and
rewriting a large table. Use the case reports and verified plan results to explain
what a developer can act on. The benchmark measures behavior on these cases.
Usability and incident reduction require observations of real teams using the tool.
