"""Train and use a four-category migration risk model."""

from __future__ import annotations

import csv
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

from joblib import dump, load
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.pipeline import make_pipeline

from cia.db import connect
from cia.lineage import LineageGraph
from cia.ml.features import INT_FEATURES, TEXT_FEATURES, database_features, migration_key, model_features, parse_change
from cia.models import Category, TestCase, load_testset

MODEL_PATH = Path("data/model.joblib")
SEED = 42


def held_out_migrations(cases: list[TestCase]) -> dict[str, list[str]]:
    migrations: dict[str, list[str]] = {}
    for case in cases:
        migrations.setdefault(migration_key(case.migration), []).append(case.id)
    return migrations


def holdout_digest(migrations: dict[str, list[str]]) -> str:
    return hashlib.sha256(json.dumps(migrations, sort_keys=True).encode()).hexdigest()


def train(source: str | Path = "data/training.csv", model_path: str | Path = MODEL_PATH,
          testset: str | Path = "eval/testset") -> dict:
    source = Path(source)
    model_path = Path(model_path)
    cases = load_testset(testset)
    if not cases:
        raise ValueError(f"No evaluation cases found in {testset}.")
    held_out = held_out_migrations(cases)

    features, labels = [], []
    excluded = []
    seen = skipped = 0
    with source.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"id", "migration", "shadow_category", "shadow_error", *TEXT_FEATURES, *INT_FEATURES}
        if missing := required.difference(reader.fieldnames or []):
            raise ValueError(f"{source} is missing columns: {', '.join(sorted(missing))}")
        for row in reader:
            seen += 1
            if not row["shadow_category"] or row["shadow_error"].startswith("TEST FAILED"):
                skipped += 1
                continue
            if matches := held_out.get(migration_key(row["migration"])):
                excluded.append({"training_id": row["id"], "case_ids": matches})
                continue
            try:
                features.append(model_features(row))
                labels.append(Category(row["shadow_category"]).value)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid training row {row['id']}: {error}") from error

    if missing := {category.value for category in Category}.difference(labels):
        raise ValueError(f"The training set has no examples left for: {', '.join(sorted(missing))}")

    classifier = make_pipeline(
        DictVectorizer(),
        RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced", random_state=SEED),
    )
    classifier.fit(features, labels)
    manifest = {
        "input_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "seed": SEED,
        "input_rows": seen,
        "invalid_shadow_runs": skipped,
        "training_rows": len(labels),
        "label_counts": {key: labels.count(key) for key in sorted(set(labels))},
        "held_out_cases": sorted(case.id for case in cases),
        "held_out_sql_sha256": holdout_digest(held_out),
        "overlapping_rows": excluded,
    }
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=model_path.parent, delete=False) as temporary:
        tmp = Path(temporary.name)
    try:
        dump({"classifier": classifier, "change_types": {row["change_type"] for row in features},
              "manifest": manifest}, tmp)
        os.replace(tmp, model_path)
    finally:
        tmp.unlink(missing_ok=True)
    model_path.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


@lru_cache(maxsize=4)
def _load_model(path: Path, modified: int, size: int) -> dict:
    # Include the file version in the cache key so a retrain replaces a loaded model.
    return load(path)


def _unsupported(note: str) -> dict:
    return {"category": None, "probabilities": {}, "supported": False, "note": note}


def predict(migration_sql: str, table_rows: int | None = None, *,
            dbname: str | None = None, queries_dir: str | None = "queries", graph: LineageGraph | None = None,
            model_path: str | Path | None = None) -> dict:
    """Predict from pre-migration metadata. The size override changes only the row-count feature."""
    path = Path(model_path if model_path is not None else MODEL_PATH).resolve()
    try:
        version = path.stat()
    except FileNotFoundError:
        return _unsupported("ML model not trained (run cia train)")
    if table_rows is not None and table_rows < 0:
        raise ValueError("table_rows must be nonnegative")
    change = parse_change(migration_sql)
    if change is None:
        return _unsupported("change is outside the supported DDL")
    model = _load_model(path, version.st_mtime_ns, version.st_size)
    if change.change_type not in model["change_types"]:
        return _unsupported("change type is absent from the fitted training set")
    with connect(dbname) as conn:
        features = database_features(conn, change, table_rows, graph, queries_dir)
    if features is None:
        return _unsupported("table or column is absent from the database catalog")
    classifier = model["classifier"]
    scores = classifier.predict_proba([features])[0]
    probabilities = {Category(label): float(p) for label, p in zip(classifier.classes_, scores, strict=True)}
    return {
        "category": max(probabilities, key=probabilities.__getitem__),
        "probabilities": probabilities,
        "supported": True,
    }
