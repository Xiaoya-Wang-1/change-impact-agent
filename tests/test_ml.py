import csv
from contextlib import nullcontext

import pytest

from cia.ml import predict, train
from cia.ml.features import INT_FEATURES, TEXT_FEATURES, migration_key, parse_change
from cia.models import Category


@pytest.mark.parametrize(("sql", "kind", "column", "target_type"), [
    ("ALTER TABLE film ALTER COLUMN cost TYPE NUMERIC(12, 2)", "alter_type", "cost", "numeric(12,2)"),
    ("ALTER TABLE film ALTER COLUMN cost SET NOT NULL", "set_not_null", "cost", ""),
    ("ALTER TABLE film DROP COLUMN cost", "drop_column", "cost", ""),
    ("ALTER TABLE film ADD CONSTRAINT nonneg CHECK (cost >= 0) NOT VALID", "add_check_not_valid", "cost", ""),
    ("ALTER TABLE film ADD COLUMN ts TIMESTAMPTZ DEFAULT clock_timestamp()",
     "add_column_volatile_default", "", "timestamp with time zone"),
    ("CREATE INDEX ix ON public.film(cost DESC)", "create_index", "cost", ""),
])
def test_feature_kinds_match_generator(sql, kind, column, target_type):
    change = parse_change(sql)
    assert (change.change_type, change.table, change.column, change.to_type) == (kind, "film", column, target_type)


@pytest.mark.parametrize("sql", [
    "DELETE FROM film WHERE cost < 0",
    "ALTER TABLE film DROP COLUMN cost CASCADE",
    "ALTER TABLE film DROP COLUMN cost; ALTER TABLE film DROP COLUMN foo",
    "ALTER TABLE film DROP COLUMN cost, DROP COLUMN foo",
    "CREATE INDEX CONCURRENTLY ix ON film(cost)",
    "CREATE INDEX ix ON film(cost) WHERE cost >= 0",
])
def test_out_of_scope_sql_abstains(sql):
    assert parse_change(sql) is None


def test_migration_overlap_keeps_meaningful_sql():
    key = migration_key("CREATE INDEX one ON public.film (cost);")
    assert key == migration_key("-- another name\nCREATE INDEX two ON film(cost)")
    assert key != migration_key("CREATE INDEX two ON film(cost) WHERE cost >= 0")
    check = "ALTER TABLE film ADD CONSTRAINT named CHECK (title = 'a')"
    assert migration_key(check) != migration_key(check.replace("'a'", "'A'"))
    assert migration_key(check) != migration_key(check + " NOT VALID")
    rename = "ALTER TABLE film RENAME COLUMN cost TO new_cost"
    assert migration_key(rename) == migration_key(rename.replace("new_cost", "actual_cost"))
    nullability = "ALTER TABLE film ALTER COLUMN cost SET NOT NULL"
    assert migration_key(nullability) != migration_key(nullability.replace("SET", "DROP"))


def test_training_excludes_held_out_sql_and_predicts_with_size_override(tmp_path, monkeypatch):
    cases = tmp_path / "cases"
    cases.mkdir()
    (cases / "one.yaml").write_text(
        "id: one\nmigration: CREATE INDEX named ON public.film(cost)\n"
        "expected: {category: safe}\nverified: true\n"
    )
    source = tmp_path / "training.csv"
    model = tmp_path / "model.joblib"
    columns = ["id", "migration", "shadow_category", "shadow_error", *TEXT_FEATURES, *INT_FEATURES]
    common = {**dict.fromkeys(TEXT_FEATURES, ""), **dict.fromkeys(INT_FEATURES, 0),
              "change_type": "create_index", "shadow_error": ""}
    rows = [
        {**common, "id": label.value, "migration": f"CREATE INDEX named ON film(cost_{label.value})",
         "shadow_category": label.value, "table_rows": index}
        for index, label in enumerate(Category, start=1)
    ]
    rows.extend([
        {**rows[0], "id": "overlap", "migration": "CREATE INDEX different_name ON film(cost)"},
        {**rows[0], "id": "failed", "shadow_category": "", "shadow_error": "TEST FAILED: unavailable"},
    ])
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    manifest = train(source, model, cases)
    assert manifest["training_rows"] == 4
    assert manifest["invalid_shadow_runs"] == 1
    assert manifest["overlapping_rows"] == [{"training_id": "overlap", "case_ids": ["one"]}]

    observed_rows = []

    def features(conn, change, override, graph, queries_dir):
        observed_rows.append(override)
        return {key: override if key == "table_rows" else common[key] for key in (*TEXT_FEATURES, *INT_FEATURES)}

    monkeypatch.setattr("cia.ml.connect", lambda _: nullcontext(None))
    monkeypatch.setattr("cia.ml.database_features", features)
    prediction = predict("CREATE INDEX forecast ON film(cost)", table_rows=50_000_000, model_path=model)
    assert observed_rows == [50_000_000]
    assert prediction["supported"]
    assert set(prediction["probabilities"]) == set(Category)
    assert sum(prediction["probabilities"].values()) == pytest.approx(1)
    assert not predict("DELETE FROM film", model_path=model)["supported"]
    assert not predict("CREATE INDEX forecast ON film(cost)", model_path=tmp_path / "missing.joblib")["supported"]
