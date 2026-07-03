# Leakage Fix & Repo Polish Implementation Plan

**Goal:** Make the flight-delay pipeline methodologically sound (no test-set leakage, temporal splits, seeded searches) and make the repo presentable to recruiters and researchers (CI, logging, README with methodology and results).

**Architecture:** The pipeline stays `main.py → runners/ → ml_algorithms/`, but the train/val/test split moves out of the trainers into `main.py` via a new `data/splitting.py` (chronological split). Trainers receive three pre-split Spark DataFrames. Decision thresholds and early stopping use the **validation** set only; the test set is touched exactly once, by `ml_algorithms/evaluation/evaluate.py`, which becomes the sole owner of `metrics.csv`.

**Tech Stack:** PySpark 3.4+, CatBoost, XGBoost, Optuna, scikit-learn, pytest, GitHub Actions.

**Context notes for the implementer:**
- Run all tests with `pytest -v` from the repo root. Spark tests use the session-scoped `spark` fixture in `tests/conftest.py`.
- Tasks 5–9 change function signatures along the call chain; `main.py` is temporarily out of sync until Task 10 rewires it. The pytest suite stays green throughout — only unit-tested pure functions are covered, and each task keeps those passing.
- The training data files are NOT available in this environment. Never try to run `main.py` end-to-end; verification is via pytest only.
- Column names like `ppt`, `tavg`, `FrioExtremo` are dataset column names — do NOT rename them in code.

---

### Task 1: Central logging — replace `print()` with module loggers

**Files:**
- Modify: `main.py`
- Modify: `util.py`
- Modify: `data/loader.py`
- Modify: `data/filtering.py`
- Modify: `runners/runners.py`
- Modify: `ml_algorithms/evaluation/evaluate.py`

- [ ] **Step 1: Run the test suite to establish a green baseline**

Run: `pytest -v`
Expected: all existing tests PASS (threshold, features, filtering).

- [ ] **Step 2: Add `logging.basicConfig` to `main.py` and swap its prints**

In `main.py`, add after the existing imports:

```python
import logging

logger = logging.getLogger(__name__)
```

At the top of `main()`, add as the first line:

```python
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
```

Replace `print(f"Final dataset rows: {df.count()}")` with `logger.info(f"Final dataset rows: {df.count()}")`.

Replace the three-line banner:

```python
        print(f"\n{'='*50}")
        print(f"Running {name}...")
        print(f"{'='*50}")
```

with:

```python
        logger.info(f"===== Running {name} =====")
```

- [ ] **Step 3: Swap prints for logger calls in `data/loader.py`**

Add at the top of `data/loader.py`:

```python
import logging

logger = logging.getLogger(__name__)
```

In `load_df`, replace:

```python
    print("CSV loaded successfully")
    print("Total rows:", df.count())
```

with:

```python
    logger.info(f"CSV loaded successfully. Total rows: {df.count()}")
```

- [ ] **Step 4: Swap prints for logger calls in `data/filtering.py`**

Add at the top of `data/filtering.py`:

```python
import logging

logger = logging.getLogger(__name__)
```

In `filter_top_airports`, replace:

```python
    print(f"Original Rows: {original_count:,}")
    print(f"Filtered Rows: {new_count:,}")
    print(f"Data Reduced by: {reduction:.2f}%")
```

with:

```python
    logger.info(f"Airport filter: {original_count:,} rows -> {new_count:,} rows ({reduction:.2f}% removed)")
```

- [ ] **Step 5: Swap prints for logger calls in `util.py` and stop double console output**

Add at the top of `util.py` (after existing imports):

```python
module_logger = logging.getLogger(__name__)
```

In `setup_run_folder`, add `logger.propagate = False` right after `logger.handlers.clear()` (the per-run logger already has its own console handler; without this, root logging from Step 2 would print every line twice).

Replace `print(f"Run directory created at: {run_dir}")` with `logger.info(f"Run directory created at: {run_dir}")`.

In `save_model` and `load_spark_model`, replace every `print(...)` with `module_logger.info(...)` (keep the messages; error handling itself is reworked later, in Task 11).

- [ ] **Step 6: Swap prints for logger calls in `runners/runners.py`**

Add at the top:

```python
import logging

module_logger = logging.getLogger(__name__)
```

In `_run_algorithm`, replace `print(f"Training {model_name} model...")` with `logger.info(f"Training {model_name} model...")`, `print("Evaluating model...")` with `logger.info("Evaluating model...")`, and `print(f"Stored in: {run_dir}")` with `logger.info(f"Stored in: {run_dir}")`. (Use the per-run `logger` returned by `setup_run_folder`, which is already in scope.)

- [ ] **Step 7: Swap prints for logger calls in `ml_algorithms/evaluation/evaluate.py`**

Add at the top (after existing imports):

```python
import logging

logger = logging.getLogger(__name__)
```

Replace each `print(...)` with `logger.info(...)`. For the metrics table in `_calculate_and_log_artifacts`, build one string:

```python
    lines = [f"{'Metric':<20} | {'Value':<10}", "-" * 33]
    lines += [f"{k:<20} | {v:.4f}" for k, v in metrics.items()]
    logger.info("===== EXTENDED MODEL METRICS =====\n" + "\n".join(lines))
```

Replace the final two prints with:

```python
    logger.info("Classification Report:\n" + classification_report(y_true, y_pred))
```

(These are the two prints at the end of `_calculate_and_log_artifacts`, after the mlflow block.)

- [ ] **Step 8: Verify no stray prints remain and tests pass**

Run: `grep -rn "print(" main.py util.py data/ runners/ ml_algorithms/ --include="*.py"`
Expected: no matches.

Run: `pytest -v`
Expected: PASS.

- [ ] **Step 9: Commit**

```bash
git add main.py util.py data/loader.py data/filtering.py runners/runners.py ml_algorithms/evaluation/evaluate.py
git commit -m "refactor: replace print() with module-level logging throughout"
```

---

### Task 2: Report rows dropped by `na.drop()` in `get_model_dataframe`

**Files:**
- Modify: `data/features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_features.py`:

```python
import logging

import pandas as pd

from data.features import get_model_dataframe

def _model_row(**overrides):
    base = {
        'Month': 1, 'Quarter': 1, 'DepTimeBlk': '0800-0859', 'ArrTimeBlk': '1000-1059',
        'City': 'X', 'DayofMonth': 1, 'DayOfWeek': 1, 'DOT_ID_Operating_Airline': 1,
        'OriginAirportID': 1, 'DestAirportID': 2, 'DistanceGroup': 1, 'ppt_label': 'low',
        'tavg_label': 'mild', 'IsUSHoliday': 0, 'FrioExtremo': 0,
        'Tail_Number': 'N1', 'ppt': 0.0, 'tavg': 15.0, 'Distance': 500.0,
        'Prior_Block_Avg_Delay': 2.0, 'YEAR MFR': '2010', 'MFR MDL CODE': 1,
        'ENG MFR MDL': 2, 'TYPE ENGINE': 3, 'Year': 2023, 'DepDel15': 0,
    }
    base.update(overrides)
    return base

def test_get_model_dataframe_logs_dropped_rows(spark, caplog):
    pdf = pd.DataFrame([_model_row(), _model_row(ppt=None)])
    df = spark.createDataFrame(pdf)
    with caplog.at_level(logging.INFO, logger="data.features"):
        result = get_model_dataframe(df)
    assert result.count() == 1
    assert any("Dropped 1" in record.message for record in caplog.records)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_features.py::test_get_model_dataframe_logs_dropped_rows -v`
Expected: FAIL — no log record contains "Dropped 1".

- [ ] **Step 3: Implement row-drop reporting**

In `data/features.py`, add at the top:

```python
import logging

logger = logging.getLogger(__name__)
```

In `get_model_dataframe`, replace:

```python
    df_model = df.select(*required_cols).na.drop()
```

with:

```python
    df_selected = df.select(*required_cols)
    before = df_selected.count()
    df_model = df_selected.na.drop()
    after = df_model.count()
    logger.info(
        f"Dropped {before - after} of {before} rows ({(before - after) / max(before, 1):.2%}) "
        f"due to nulls (mostly failed FAA tail-number joins)"
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_features.py -v`
Expected: PASS (all tests, old and new).

- [ ] **Step 5: Commit**

```bash
git add data/features.py tests/test_features.py
git commit -m "feat: log row count dropped by na.drop in get_model_dataframe"
```

---

### Task 3: Temporal train/val/test split

**Files:**
- Create: `data/splitting.py`
- Test: `tests/test_splitting.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_splitting.py`:

```python
from data.splitting import temporal_split

def _make_df(spark):
    rows = [(2023, m, d) for m in range(1, 13) for d in (1, 15)]
    return spark.createDataFrame(rows, ["Year", "Month", "DayofMonth"])

def _date_keys(sdf):
    return [r.Year * 10000 + r.Month * 100 + r.DayofMonth for r in sdf.collect()]

def test_split_is_chronological(spark):
    train, val, test = temporal_split(_make_df(spark), train_frac=0.6, val_frac=0.2)
    assert max(_date_keys(train)) <= min(_date_keys(val))
    assert max(_date_keys(val)) <= min(_date_keys(test))

def test_split_partitions_all_rows(spark):
    df = _make_df(spark)
    train, val, test = temporal_split(df)
    assert train.count() + val.count() + test.count() == df.count()
    assert train.count() > 0 and val.count() > 0 and test.count() > 0

def test_split_does_not_leak_helper_column(spark):
    train, val, test = temporal_split(_make_df(spark))
    for part in (train, val, test):
        assert "Date_Key" not in part.columns
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_splitting.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'data.splitting'`.

- [ ] **Step 3: Implement `data/splitting.py`**

```python
import logging

from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

DATE_KEY_COL = "Date_Key"

def temporal_split(df, train_frac=0.6, val_frac=0.2):
    """Split chronologically: train on the earliest dates, test on the latest.

    Flight delays are a time series; a random split would let the model train
    on flights from the same days it is tested on. Returns (train, val, test)
    DataFrames without the helper date column.
    """
    keyed = df.withColumn(
        DATE_KEY_COL,
        F.col("Year").cast("int") * 10000
        + F.col("Month").cast("int") * 100
        + F.col("DayofMonth").cast("int"),
    )
    train_cut, val_cut = keyed.approxQuantile(
        DATE_KEY_COL, [train_frac, train_frac + val_frac], 0.001
    )

    train = keyed.filter(F.col(DATE_KEY_COL) <= train_cut).drop(DATE_KEY_COL)
    val = keyed.filter(
        (F.col(DATE_KEY_COL) > train_cut) & (F.col(DATE_KEY_COL) <= val_cut)
    ).drop(DATE_KEY_COL)
    test = keyed.filter(F.col(DATE_KEY_COL) > val_cut).drop(DATE_KEY_COL)

    logger.info(f"Temporal split cutoffs: train <= {train_cut:.0f}, val <= {val_cut:.0f}")
    return train, val, test
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_splitting.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add data/splitting.py tests/test_splitting.py
git commit -m "feat: add chronological train/val/test split to prevent temporal leakage"
```

---

### Task 4: Train-fitted category encoding for XGBoost

The old `_label_encode` fitted `LabelEncoder` on the full dataset (leakage) and crashed on unseen categories. Replace it with maps fitted on train only; unseen values become `-1`.

**Files:**
- Modify: `ml_algorithms/xgboost_trainer.py`
- Test: `tests/test_xgboost_encoding.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_xgboost_encoding.py`:

```python
import pandas as pd

from ml_algorithms.xgboost_trainer import _encode_frames

def test_encoding_fitted_on_train_only():
    train = pd.DataFrame({"c": ["a", "b", "a"]})
    val = pd.DataFrame({"c": ["b"]})
    test = pd.DataFrame({"c": ["a"]})
    (tr, va, te), maps = _encode_frames(train, val, test, ["c"])
    assert maps == {"c": {"a": 0, "b": 1}}
    assert tr["c"].tolist() == [0, 1, 0]
    assert va["c"].tolist() == [1]
    assert te["c"].tolist() == [0]

def test_unseen_categories_map_to_minus_one():
    train = pd.DataFrame({"c": ["a", "b"]})
    val = pd.DataFrame({"c": ["zzz"]})
    test = pd.DataFrame({"c": ["b", "unseen"]})
    (tr, va, te), _ = _encode_frames(train, val, test, ["c"])
    assert va["c"].tolist() == [-1]
    assert te["c"].tolist() == [1, -1]

def test_original_frames_not_mutated():
    train = pd.DataFrame({"c": ["a"]})
    val = pd.DataFrame({"c": ["a"]})
    test = pd.DataFrame({"c": ["a"]})
    _encode_frames(train, val, test, ["c"])
    assert train["c"].tolist() == ["a"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_xgboost_encoding.py -v`
Expected: FAIL with `ImportError: cannot import name '_encode_frames'`.

- [ ] **Step 3: Implement `_encode_frames` in `ml_algorithms/xgboost_trainer.py`**

Delete `_label_encode` and the `from sklearn.preprocessing import LabelEncoder` import. Add:

```python
def _encode_frames(train_pdf, val_pdf, test_pdf, valid_cats):
    """Integer-encode categoricals with maps fitted on train only.

    Categories unseen at train time encode to -1, so validation/test rows
    can never inform the encoding.
    """
    maps = {
        c: {v: i for i, v in enumerate(sorted(train_pdf[c].unique()))}
        for c in valid_cats
    }
    encoded = []
    for pdf in (train_pdf, val_pdf, test_pdf):
        pdf = pdf.copy()
        for c in valid_cats:
            pdf[c] = pdf[c].map(maps[c]).fillna(-1).astype(int)
        encoded.append(pdf)
    return tuple(encoded), maps
```

(The rest of `train_xgboost` still references `_label_encode` at this point — that call site is rewritten in Task 7. The module must still import cleanly: verify no remaining references to `LabelEncoder`. Change the `encode_fn=_label_encode` argument to `encode_fn=_encode_frames` now so the module has no undefined names; the signature mismatch is resolved in Tasks 5 and 7.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_xgboost_encoding.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add ml_algorithms/xgboost_trainer.py tests/test_xgboost_encoding.py
git commit -m "feat: fit XGBoost category encoding on train split only, map unseen to -1"
```

---

### Task 5: `prepare_pandas_data` takes pre-split DataFrames

**Files:**
- Modify: `ml_algorithms/_pandas_helpers.py`
- Test: `tests/test_pandas_helpers.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_pandas_helpers.py`:

```python
import logging

from ml_algorithms._pandas_helpers import prepare_pandas_data

test_logger = logging.getLogger("test_pandas_helpers")

def test_prepare_uses_provided_splits(spark):
    cols = ["c1", "n1", "DepDel15"]
    train = spark.createDataFrame([("a", 1.0, 0), ("b", 2.0, 1), ("a", 5.0, 0)], cols)
    val = spark.createDataFrame([("a", 3.0, 0)], cols)
    test = spark.createDataFrame([("b", 4.0, 1)], cols)

    splits, encoders = prepare_pandas_data(
        train, val, test, ["c1", "not_in_df"], ["n1"], "DepDel15", test_logger
    )

    assert len(splits["X_train"]) == 3
    assert len(splits["X_val"]) == 1
    assert len(splits["X_test"]) == 1
    assert splits["valid_cats"] == ["c1"]
    assert splits["feature_cols"] == ["c1", "n1"]
    assert splits["X_train"]["c1"].dtype == object  # cats coerced to str
    assert splits["y_test"].tolist() == [1]
    assert encoders is None
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pandas_helpers.py -v`
Expected: FAIL with a `TypeError` about arguments (old signature takes one df).

- [ ] **Step 3: Rewrite `prepare_pandas_data`**

In `ml_algorithms/_pandas_helpers.py`, remove the `from sklearn.model_selection import train_test_split` import and replace the whole `prepare_pandas_data` function with:

```python
def prepare_pandas_data(train_df, val_df, test_df, categorical_cols, numerical_cols,
                        label_col, logger, encode_fn=None):
    """Convert pre-split Spark DFs to pandas, validate columns, optionally encode.

    The split happens upstream (temporal split in main.py); nothing here may
    look at val/test when fitting encoders.
    """
    train_pdf = train_df.toPandas()
    val_pdf = val_df.toPandas()
    test_pdf = test_df.toPandas()

    available_cols = train_pdf.columns.tolist()
    valid_cats = [c for c in categorical_cols if c in available_cols]
    valid_nums = [c for c in numerical_cols if c in available_cols]

    missing_cols = set(categorical_cols + numerical_cols) - set(available_cols)
    if missing_cols:
        logger.warning(f"The following columns are missing and will be excluded: {missing_cols}")

    for pdf in (train_pdf, val_pdf, test_pdf):
        for c in valid_cats:
            pdf[c] = pdf[c].astype(str)

    encoders = None
    if encode_fn:
        (train_pdf, val_pdf, test_pdf), encoders = encode_fn(train_pdf, val_pdf, test_pdf, valid_cats)

    feature_cols = valid_cats + valid_nums
    splits = {
        "X_train": train_pdf[feature_cols], "y_train": train_pdf[label_col],
        "X_val": val_pdf[feature_cols], "y_val": val_pdf[label_col],
        "X_test": test_pdf[feature_cols], "y_test": test_pdf[label_col],
        "valid_cats": valid_cats,
        "feature_cols": feature_cols,
    }
    return splits, encoders
```

(`evaluate_and_save` is rewritten in the next task; the trainers' call sites in Task 7.)

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pandas_helpers.py -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add ml_algorithms/_pandas_helpers.py tests/test_pandas_helpers.py
git commit -m "refactor: prepare_pandas_data consumes pre-split DataFrames"
```

---

### Task 6: Tune the decision threshold on validation, not test

This is the core leakage fix for the pandas path. `evaluate_and_save` also stops writing `metrics.csv` — `ml_algorithms/evaluation/evaluate.py` becomes its only owner (previously both wrote it with different schemas and one silently overwrote the other).

**Files:**
- Modify: `ml_algorithms/_pandas_helpers.py`
- Test: `tests/test_pandas_helpers.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_pandas_helpers.py`:

```python
import numpy as np
import pandas as pd

from ml_algorithms._pandas_helpers import evaluate_and_save

class _DummyModel:
    """Predicts exactly the probability stored in feature column 'p'."""

    def predict_proba(self, X):
        p = X["p"].to_numpy()
        return np.column_stack([1 - p, p])

def test_threshold_tuned_on_validation_not_test(tmp_path):
    splits = {
        # Validation: perfect separation at 0.8
        "X_val": pd.DataFrame({"p": [0.9, 0.8, 0.2, 0.1]}),
        "y_val": pd.Series([1, 1, 0, 0]),
        # Test: if (wrongly) tuned on test, the sweep would pick 0.6
        "X_test": pd.DataFrame({"p": [0.6, 0.4]}),
        "y_test": pd.Series([1, 0]),
        "feature_cols": ["p"],
    }
    test_ret_df, best_thr = evaluate_and_save(
        _DummyModel(), splits, [1.0], str(tmp_path), "DepDel15", test_logger
    )
    assert best_thr == 0.8
    # Frozen threshold applied to test probabilities [0.6, 0.4] -> both below 0.8
    assert test_ret_df["prediction"].tolist() == [0, 0]
    assert (tmp_path / "threshold_tuning.csv").exists()
    assert (tmp_path / "feature_importances.csv").exists()
    assert not (tmp_path / "metrics.csv").exists()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/test_pandas_helpers.py::test_threshold_tuned_on_validation_not_test -v`
Expected: FAIL (old signature/behavior tunes on `y_test` and writes `metrics.csv`).

- [ ] **Step 3: Rewrite `evaluate_and_save`**

Replace the whole `evaluate_and_save` function in `ml_algorithms/_pandas_helpers.py` with:

```python
def evaluate_and_save(model, splits, importances, run_dir, label_col, logger, beta=0.3):
    """Tune the threshold on VALIDATION, freeze it, then score the test set once.

    Full test metrics/plots are produced later by evaluation/evaluate.py, which
    owns metrics.csv; here we only persist the tuning result and importances.
    """
    y_val_probs = model.predict_proba(splits["X_val"])[:, 1]
    best_thr, best_fbeta = find_best_threshold_pandas(
        splits["y_val"].to_numpy(), y_val_probs, beta=beta
    )
    logger.info(f"Threshold tuned on validation. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    y_test_probs = model.predict_proba(splits["X_test"])[:, 1]
    y_pred_final = (y_test_probs >= best_thr).astype(int)

    if run_dir:
        feat_imp_df = pd.DataFrame(
            list(zip(splits["feature_cols"], importances)), columns=["Feature", "Importance"]
        )
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(
            os.path.join(run_dir, "feature_importances.csv"), index=False
        )
        pd.DataFrame([{
            "best_threshold": best_thr, "best_fbeta_score": best_fbeta, "beta": beta
        }]).to_csv(os.path.join(run_dir, "threshold_tuning.csv"), index=False)
        logger.info("Artifacts saved.")

    test_ret_df = splits["X_test"].copy()
    test_ret_df[label_col] = splits["y_test"].to_numpy()
    test_ret_df["probability"] = y_test_probs
    test_ret_df["prediction"] = y_pred_final
    return test_ret_df, best_thr
```

Remove the now-unused sklearn metric imports at the top of the file, leaving:

```python
import os

import pandas as pd

from ml_algorithms.threshold import find_best_threshold_pandas
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `pytest tests/test_pandas_helpers.py -v`
Expected: PASS (both tests).

- [ ] **Step 5: Commit**

```bash
git add ml_algorithms/_pandas_helpers.py tests/test_pandas_helpers.py
git commit -m "fix: tune decision threshold on validation set, not test set"
```

---

### Task 7: CatBoost & XGBoost trainers — validation early stopping, seeded Optuna

Final models must never see the test set: they train on the train split and early-stop on validation. Optuna gets a seeded sampler for reproducibility.

**Files:**
- Modify: `ml_algorithms/catboost_trainer.py`
- Modify: `ml_algorithms/xgboost_trainer.py`

- [ ] **Step 1: Rewrite `ml_algorithms/catboost_trainer.py`**

Full new content:

```python
import os

import optuna
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from ml_algorithms._pandas_helpers import prepare_pandas_data, evaluate_and_save

def train_catboost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                   label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting CatBoost Training (Precision Focused: F-Beta Tuning) ===")

    splits, _ = prepare_pandas_data(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col, logger
    )
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    cat_feature_indices = [splits["feature_cols"].index(c) for c in splits["valid_cats"]]
    logger.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_catboost_trials.csv")

    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 500, 2000),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_int("l2_leaf_reg", 1, 10),
            "auto_class_weights": "Balanced",
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
            "verbose": False,
            "random_seed": 42
        }

        model = CatBoostClassifier(**params, cat_features=cat_feature_indices)
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            use_best_model=True
        )

        y_val_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_val_prob)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    logger.info(f"Best Params found: {best_params}")

    if run_dir:
        study.trials_dataframe().to_csv(trial_csv_path, index=False)

    # Final fit: train split only, early stopping on VALIDATION (never test)
    final_cb = CatBoostClassifier(
        **best_params,
        auto_class_weights="Balanced",
        eval_metric="PRAUC",
        verbose=False,
        cat_features=cat_feature_indices,
        random_seed=42
    )
    final_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
        use_best_model=True
    )

    importances = final_cb.get_feature_importance()
    test_ret_df, best_thr = evaluate_and_save(
        final_cb, splits, importances, run_dir, label_col, logger
    )

    return final_cb, test_ret_df, best_thr
```

- [ ] **Step 2: Rewrite `ml_algorithms/xgboost_trainer.py`**

Full new content (keeps the `_encode_frames` function added in Task 4 verbatim at the top, below the imports):

```python
import os

import joblib
import optuna
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

from ml_algorithms._pandas_helpers import prepare_pandas_data, evaluate_and_save

def _encode_frames(train_pdf, val_pdf, test_pdf, valid_cats):
    """Integer-encode categoricals with maps fitted on train only.

    Categories unseen at train time encode to -1, so validation/test rows
    can never inform the encoding.
    """
    maps = {
        c: {v: i for i, v in enumerate(sorted(train_pdf[c].unique()))}
        for c in valid_cats
    }
    encoded = []
    for pdf in (train_pdf, val_pdf, test_pdf):
        pdf = pdf.copy()
        for c in valid_cats:
            pdf[c] = pdf[c].map(maps[c]).fillna(-1).astype(int)
        encoded.append(pdf)
    return tuple(encoded), maps

def train_xgboost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                  label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting XGBoost Training (Precision Focused: F-Beta Tuning) ===")

    splits, category_maps = prepare_pandas_data(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col,
        logger, encode_fn=_encode_frames
    )
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    pos_count = int(y_train.sum())
    neg_count = len(y_train) - pos_count
    pos_weight = neg_count / pos_count
    logger.info(f"Computed scale_pos_weight: {pos_weight:.4f}")
    logger.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_xgboost_trials.csv")

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
            "scale_pos_weight": pos_weight,
            "random_state": 42,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "early_stopping_rounds": 50
        }

        model = XGBClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        y_val_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_val_prob)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["scale_pos_weight"] = pos_weight
    best_params["early_stopping_rounds"] = 50
    logger.info(f"Best Params found: {best_params}")

    if run_dir:
        study.trials_dataframe().to_csv(trial_csv_path, index=False)

    # Final fit: train split only, early stopping on VALIDATION (never test)
    final_xgb = XGBClassifier(
        **best_params,
        random_state=42,
        tree_method="hist",
        eval_metric="logloss"
    )
    final_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    if run_dir and category_maps:
        joblib.dump(category_maps, os.path.join(run_dir, "category_maps.pkl"))

    importances = final_xgb.feature_importances_
    test_ret_df, best_thr = evaluate_and_save(
        final_xgb, splits, importances, run_dir, label_col, logger
    )

    return final_xgb, test_ret_df, best_thr
```

- [ ] **Step 3: Run the full test suite**

Run: `pytest -v`
Expected: PASS (encoding tests exercise `_encode_frames`; trainer functions themselves need real data and are not unit-tested).

- [ ] **Step 4: Commit**

```bash
git add ml_algorithms/catboost_trainer.py ml_algorithms/xgboost_trainer.py
git commit -m "fix: early-stop final CatBoost/XGBoost fits on validation; seed Optuna"
```

---

### Task 8: Spark trainers — pre-split data, validation-tuned threshold, seeded grid sampling

**Files:**
- Modify: `ml_algorithms/_spark_helpers.py`
- Modify: `ml_algorithms/gbt_trainer.py`
- Modify: `ml_algorithms/rf_trainer.py`
- Test: `tests/test_spark_helpers.py`

- [ ] **Step 1: Write the failing tests for grid sampling**

Create `tests/test_spark_helpers.py`:

```python
from ml_algorithms._spark_helpers import sample_param_grid

PARAM_SPACE = {"a": [1, 2, 3], "b": ["x", "y"]}  # grid size 6

def test_no_duplicate_combinations():
    sampled = sample_param_grid(PARAM_SPACE, n_trials=6)
    as_tuples = [tuple(sorted(p.items())) for p in sampled]
    assert len(as_tuples) == len(set(as_tuples)) == 6

def test_respects_n_trials():
    assert len(sample_param_grid(PARAM_SPACE, n_trials=4)) == 4

def test_n_trials_larger_than_grid_returns_whole_grid():
    assert len(sample_param_grid(PARAM_SPACE, n_trials=50)) == 6

def test_deterministic_for_same_seed():
    assert sample_param_grid(PARAM_SPACE, 4, seed=7) == sample_param_grid(PARAM_SPACE, 4, seed=7)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `pytest tests/test_spark_helpers.py -v`
Expected: FAIL with `ImportError: cannot import name 'sample_param_grid'`.

- [ ] **Step 3: Rewrite `ml_algorithms/_spark_helpers.py`**

Full new content:

```python
import itertools
import os
import random

import pandas as pd
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml import Pipeline

from ml_algorithms.threshold import find_best_threshold_spark

def build_feature_pipeline(categorical_cols, numerical_cols):
    """Build a StringIndexer + VectorAssembler pipeline for Spark ML models."""
    stages = []
    idx_cols = []
    for c in categorical_cols:
        out_col = f"{c}_indexed"
        indexer = StringIndexer(inputCol=c, outputCol=out_col, handleInvalid="keep")
        stages.append(indexer)
        idx_cols.append(out_col)

    assembler = VectorAssembler(inputCols=idx_cols + numerical_cols, outputCol="features")
    stages.append(assembler)

    return Pipeline(stages=stages), idx_cols

def sample_param_grid(param_space, n_trials, seed=42):
    """Sample hyperparameter combinations without replacement, deterministically."""
    grid = [dict(zip(param_space, combo)) for combo in itertools.product(*param_space.values())]
    rng = random.Random(seed)
    if n_trials >= len(grid):
        rng.shuffle(grid)
        return grid
    return rng.sample(grid, n_trials)

def tune_threshold_and_save(val_preds, label_col, idx_cols, numerical_cols,
                            importances, run_dir, logger, beta=0.3):
    """Tune the decision threshold on VALIDATION predictions and save artifacts.

    Test-set metrics are produced later by evaluation/evaluate.py with this
    frozen threshold; nothing here may look at the test set.
    """
    best_thr, best_fbeta, _ = find_best_threshold_spark(val_preds, label_col, beta=beta)
    logger.info(f"Threshold tuned on validation. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        feat_names = idx_cols + numerical_cols
        feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(
            os.path.join(run_dir, "feature_importances.csv"), index=False
        )
        pd.DataFrame([{
            "best_threshold": best_thr, "best_fbeta_score": best_fbeta, "beta": beta
        }]).to_csv(os.path.join(run_dir, "threshold_tuning.csv"), index=False)

    return best_thr
```

(The old `evaluate_spark_model` is deleted: its test-set metric computation duplicated `evaluation/evaluate.py`, which now solely owns `metrics.csv`.)

- [ ] **Step 4: Rewrite `ml_algorithms/gbt_trainer.py`**

Full new content:

```python
from pyspark.ml import PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from ml_algorithms._spark_helpers import (
    build_feature_pipeline, sample_param_grid, tune_threshold_and_save,
)

def train_gradient_boost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                         label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting Optimized GBT (Precision Focused: F0.3 Tuning) ===")

    prep_pipeline, idx_cols = build_feature_pipeline(categorical_cols, numerical_cols)
    prep_model = prep_pipeline.fit(train_df)

    train_cached = prep_model.transform(train_df).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()

    logger.info(f"Training rows: {train_cached.count()}")

    param_space = {
        "maxIter": [20, 50, 70],
        "maxDepth": [2, 5, 7],
        "stepSize": [0.05, 0.1],
        "subsamplingRate": [0.7, 0.8],
        "maxBins": [512]
    }
    candidates = sample_param_grid(param_space, n_trials)

    best_metric = 0.0
    best_params = candidates[0]
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial, params in enumerate(candidates, start=1):
        gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        model = gbt.fit(train_cached)
        metric_val = evaluator.evaluate(model.transform(val_cached))

        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logger.info(f"Trial {trial}: AUC-PR={metric_val:.4f} | Params={params}")

    logger.info(f"Best Params found: {best_params}")

    final_gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_gbt = final_gbt.fit(train_cached)

    val_preds = best_model_gbt.transform(val_cached)
    importances = best_model_gbt.featureImportances.toArray()
    best_thr = tune_threshold_and_save(
        val_preds, label_col, idx_cols, numerical_cols, importances, run_dir, logger
    )

    train_cached.unpersist()
    val_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_gbt]), test_df, best_thr
```

- [ ] **Step 5: Rewrite `ml_algorithms/rf_trainer.py`**

Full new content:

```python
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from ml_algorithms._spark_helpers import (
    build_feature_pipeline, sample_param_grid, tune_threshold_and_save,
)

def train_random_forest(train_df, val_df, test_df, categorical_cols, numerical_cols,
                        label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting Optimized Random Forest (Precision Focused: F0.3 Tuning) ===")

    prep_pipeline, idx_cols = build_feature_pipeline(categorical_cols, numerical_cols)
    prep_model = prep_pipeline.fit(train_df)

    train_cached = prep_model.transform(train_df).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()

    logger.info(f"Training rows: {train_cached.count()}")

    param_space = {
        "numTrees": [20, 50, 80],
        "maxDepth": [3, 5, 7, 10],
        "subsamplingRate": [0.7, 0.8, 0.9],
        "maxBins": [512, 1024],
        "featureSubsetStrategy": ["auto", "sqrt", "log2"]
    }
    candidates = sample_param_grid(param_space, n_trials)

    best_metric = 0.0
    best_params = candidates[0]
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial, params in enumerate(candidates, start=1):
        rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        model = rf.fit(train_cached)
        metric_val = evaluator.evaluate(model.transform(val_cached))

        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logger.info(f"Trial {trial}: AUC-PR={metric_val:.4f} | Params={params}")

    logger.info(f"Best Params found: {best_params}")

    final_rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_rf = final_rf.fit(train_cached)

    val_preds = best_model_rf.transform(val_cached)
    importances = best_model_rf.featureImportances.toArray()
    best_thr = tune_threshold_and_save(
        val_preds, label_col, idx_cols, numerical_cols, importances, run_dir, logger
    )

    train_cached.unpersist()
    val_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_rf]), test_df, best_thr
```

- [ ] **Step 6: Run the full test suite**

Run: `pytest -v`
Expected: PASS (including the 4 new `test_spark_helpers.py` tests).

- [ ] **Step 7: Commit**

```bash
git add ml_algorithms/_spark_helpers.py ml_algorithms/gbt_trainer.py ml_algorithms/rf_trainer.py tests/test_spark_helpers.py
git commit -m "fix: Spark trainers tune threshold on validation; seeded no-repeat grid search"
```

---

### Task 9: Configurable Spark resources (fixes the SLURM mismatch)

The SLURM job requests 16 CPUs / 45 GB but `create_spark` hardcodes `local[4]` / 4 GB — cluster runs waste 12 cores.

**Files:**
- Modify: `data/loader.py`
- Modify: `run_batch.sbatch`

- [ ] **Step 1: Parameterize `create_spark`**

In `data/loader.py`, replace `create_spark` with:

```python
def create_spark(cores=4, memory="4g"):
    spark = (
        SparkSession.builder
        .appName("FlightDelayPrediction")
        .master(f"local[{cores}]")
        .config("spark.driver.memory", memory)
        .config("spark.executor.memory", memory)
        .config("spark.executor.memoryOverhead", "1g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.python.worker.memory", "512m")
        .config("spark.python.worker.faulthandler.enabled", "true")
        .getOrCreate()
    )
    return spark
```

- [ ] **Step 2: Update `run_batch.sbatch` to use the allocated resources**

Replace the last line of `run_batch.sbatch`:

```bash
srun --export=ALL python main.py --algorithm all --trials 20
```

with:

```bash
srun --export=ALL python main.py --algorithm all --trials 20 --spark-cores 16 --spark-memory 40g
```

(The `--spark-cores`/`--spark-memory` CLI flags are added to `main.py` in Task 10; committing both here is fine because the sbatch script is only executed manually on the cluster.)

- [ ] **Step 3: Run tests and commit**

Run: `pytest -v`
Expected: PASS.

```bash
git add data/loader.py run_batch.sbatch
git commit -m "fix: make Spark cores/memory configurable; use full SLURM allocation"
```

---

### Task 10: Rewire `main.py` and `runners/runners.py` for the temporal split

**Files:**
- Modify: `main.py`
- Modify: `runners/runners.py`

- [ ] **Step 1: Rewrite `runners/runners.py`**

Full new content:

```python
import logging

from ml_algorithms.xgboost_trainer import train_xgboost
from ml_algorithms.catboost_trainer import train_catboost
from ml_algorithms.gbt_trainer import train_gradient_boost
from ml_algorithms.rf_trainer import train_random_forest
from ml_algorithms.evaluation.evaluate import test_model, test_model_pandas
from util import setup_run_folder, save_model

module_logger = logging.getLogger(__name__)

def _eval_pandas(test_df, categorical_cols, numerical_cols, label_col, model, run_dir, threshold):
    test_model_pandas(
        test_df=test_df, categorical_cols=categorical_cols,
        numerical_cols=numerical_cols, label_col=label_col,
        model=model, run_dir=run_dir, threshold=threshold
    )

def _eval_spark(test_df, categorical_cols, numerical_cols, label_col, model, run_dir, threshold):
    test_model(
        test_df=test_df, label_col=label_col,
        pipeline_model=model, run_dir=run_dir, threshold=threshold
    )

def _run_algorithm(model_name, train_fn, eval_fn, categorical_cols, numerical_cols,
                   label_col, splits, n_trials):
    run_dir, logger = setup_run_folder(model_name)
    train_df, val_df, test_df = splits

    logger.info(f"Training {model_name} model...")
    model, eval_test_df, best_thr = train_fn(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col,
        logger, run_dir=run_dir, n_trials=n_trials
    )

    logger.info("Evaluating model on the held-out test set...")
    eval_fn(eval_test_df, categorical_cols, numerical_cols, label_col, model, run_dir, best_thr)

    save_model(run_dir, model)
    del model
    logger.info(f"Stored in: {run_dir}")

def run_xgboost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("XGBoost", train_xgboost, _eval_pandas,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)

def run_catboost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("CatBoost", train_catboost, _eval_pandas,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)

def run_gradient_boost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("GradientBoost", train_gradient_boost, _eval_spark,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)

def run_random_forest(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("RandomForest", train_random_forest, _eval_spark,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)
```

- [ ] **Step 2: Rewrite `main.py`**

Full new content:

```python
"""Flight Delay Prediction - ML Training Pipeline"""
import argparse
import logging

from data.loader import create_spark, load_df
from data.enrichment import enrich_with_aircraft_data
from data.filtering import filter_top_airports, filter_top_tail_numbers
from data.features import add_prior_block_features, get_model_dataframe, get_feature_columns
from data.splitting import temporal_split
from runners.runners import run_catboost, run_xgboost, run_gradient_boost, run_random_forest

logger = logging.getLogger(__name__)

ALGORITHMS = {
    "catboost": run_catboost,
    "xgboost": run_xgboost,
    "gbt": run_gradient_boost,
    "rf": run_random_forest,
}

def parse_args():
    parser = argparse.ArgumentParser(description="Train flight delay prediction models")
    parser.add_argument("--algorithm", choices=[*ALGORITHMS, "all"], required=True,
                        help="Algorithm to train (or 'all' for every algorithm)")
    parser.add_argument("--trials", type=int, default=20,
                        help="Number of hyperparameter tuning trials (default: 20)")
    parser.add_argument("--dataset", default="datasets/FlightData_Silver.csv",
                        help="Path to the flight data CSV")
    parser.add_argument("--tail-numbers", default="datasets/Tailnumber_lookup.csv",
                        help="Path to the tail number lookup CSV")
    parser.add_argument("--spark-cores", type=int, default=4,
                        help="Number of local Spark cores (default: 4)")
    parser.add_argument("--spark-memory", default="4g",
                        help="Spark driver/executor memory (default: 4g)")
    return parser.parse_args()

def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args()
    spark = create_spark(cores=args.spark_cores, memory=args.spark_memory)
    spark.sparkContext.setLogLevel("ERROR")

    # Data pipeline
    df = load_df(spark, args.dataset)
    df = enrich_with_aircraft_data(df, spark, args.tail_numbers)
    df = filter_top_airports(df)
    df = filter_top_tail_numbers(df)
    df = add_prior_block_features(df)

    # Chronological split BEFORE model-frame prep: train on the past, test on the future
    train_df, val_df, test_df = temporal_split(df)
    train_df = get_model_dataframe(train_df).cache()
    val_df = get_model_dataframe(val_df).cache()
    test_df = get_model_dataframe(test_df).cache()
    logger.info(
        f"Split rows - train: {train_df.count()}, val: {val_df.count()}, test: {test_df.count()}"
    )

    # Feature definitions
    cat_cols, num_cols = get_feature_columns()
    label_col = "DepDel15"

    # Run selected algorithm(s)
    algos = ALGORITHMS if args.algorithm == "all" else {args.algorithm: ALGORITHMS[args.algorithm]}
    for name, runner in algos.items():
        logger.info(f"===== Running {name} =====")
        runner(cat_cols, num_cols, label_col, (train_df, val_df, test_df), n_trials=args.trials)

    spark.stop()

if __name__ == "__main__":
    main()
```

- [ ] **Step 3: Verify everything imports and tests pass**

Run: `python -c "import main; import runners.runners"` (from the repo root; requires the venv with pyspark installed)
Expected: no output, exit 0.

Run: `pytest -v`
Expected: PASS.

- [ ] **Step 4: Commit**

```bash
git add main.py runners/runners.py
git commit -m "refactor: wire temporal split through main and runners"
```

---

### Task 11: Fail loudly in `save_model` / `load_spark_model`

A swallowed save failure at the end of a 30-hour SLURM run silently loses the model. Replace defensive try/except with an explicit capability check.

**Files:**
- Modify: `util.py`

- [ ] **Step 1: Rewrite `save_model` and `load_spark_model`**

Replace both functions in `util.py` with:

```python
def save_model(run_dir, model):
    """Save Spark ML models via .write(), anything else via joblib. Raises on failure."""
    model_dir = os.path.join(run_dir, "model")

    if hasattr(model, "write"):
        model.write().overwrite().save(model_dir)
        module_logger.info(f"Saved Spark ML model to: {model_dir}")
    else:
        os.makedirs(model_dir, exist_ok=True)
        model_path = os.path.join(model_dir, "model.pkl")
        joblib.dump(model, model_path)
        module_logger.info(f"Saved model with joblib to: {model_path}")

def load_spark_model(run_dir):
    """Load a Spark PipelineModel from a run directory. Raises on failure."""
    model_path = os.path.join(run_dir, "model")
    model = PipelineModel.load(model_path)
    module_logger.info(f"Model loaded successfully from: {model_path}")
    return model
```

(`module_logger` was added to `util.py` in Task 1.)

- [ ] **Step 2: Run tests and commit**

Run: `pytest -v`
Expected: PASS.

```bash
git add util.py
git commit -m "fix: save_model/load_spark_model raise on failure instead of swallowing errors"
```

---

### Task 12: Version-bounded requirements + GitHub Actions CI

**Files:**
- Modify: `requirements.txt`
- Create: `.github/workflows/ci.yml`

- [ ] **Step 1: Add version bounds to `requirements.txt`**

Full new content:

```
pyspark>=3.4,<4.0
catboost>=1.2
xgboost>=2.0
optuna>=3.4
scikit-learn>=1.3
pandas>=2.0
numpy>=1.24,<3.0
matplotlib>=3.7
seaborn>=0.13
mlflow>=2.9
scipy>=1.11
joblib>=1.3
pytest>=8.0
```

- [ ] **Step 2: Create `.github/workflows/ci.yml`**

```yaml
name: CI

on:
  push:
    branches: [main]
  pull_request:

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-java@v4
        with:
          distribution: temurin
          java-version: "17"
      - uses: actions/setup-python@v5
        with:
          python-version: "3.10"
          cache: pip
      - name: Install dependencies
        run: pip install -r requirements.txt
      - name: Run tests
        run: pytest -v
```

- [ ] **Step 3: Verify install still resolves locally**

Run: `pip install -r requirements.txt --dry-run` (in the project venv)
Expected: resolves without conflicts. If the venv's pip is older than 22.2 and doesn't support `--dry-run`, skip this step — CI will validate resolution.

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .github/workflows/ci.yml
git commit -m "ci: add GitHub Actions test workflow and version-bounded requirements"
```

---

### Task 13: README overhaul — methodology, data sources, results scaffold

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Determine the GitHub repo slug for the CI badge**

Run: `git remote get-url origin`
- If it prints a GitHub URL, extract `OWNER/REPO` from it and use it in the badge below.
- If there is no remote or it is not GitHub, omit the badge line entirely.

- [ ] **Step 2: Rewrite `README.md`**

Full new content (replace `OWNER/REPO` per Step 1):

```markdown
# Flight Delay Prediction with Machine Learning

[![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)](https://github.com/OWNER/REPO/actions/workflows/ci.yml)

Bachelor's Thesis (TFG) project that predicts US domestic flight departure delays
(≥ 15 minutes, `DepDel15`) using PySpark and four gradient-boosting / ensemble models,
optimized for **precision** — a delay warning is only useful if it is usually right.

## Overview

The pipeline joins flight records with daily weather and FAA aircraft-registry
metadata, engineers lagged congestion features, and trains four classifiers with
hyperparameter search. Model selection and threshold tuning use a chronologically
earlier validation window; the most recent window is held out for a single final
evaluation.

### Algorithms

- **CatBoost** — gradient boosting with native categorical support (Optuna tuning)
- **XGBoost** — gradient boosting with train-fitted integer encoding (Optuna tuning)
- **Gradient Boosted Trees (GBT)** — PySpark ML implementation (seeded random search)
- **Random Forest** — PySpark ML implementation (seeded random search)

## Methodology

Design choices a reviewer should know about:

- **Temporal split.** Data is split chronologically (60% train / 20% validation /
  20% test by date), so models are always evaluated on flights *after* those they
  trained on. A random split would leak same-day information.
- **Leakage-free tuning.** Hyperparameters, early stopping, and the decision
  threshold are all selected on the validation window. The test window is scored
  exactly once, with everything frozen.
- **Precision-focused threshold.** The decision threshold maximizes F-beta with
  β = 0.3, weighting precision over recall, via a single-pass cumulative sweep
  over binned probabilities (`ml_algorithms/threshold.py`).
- **Class imbalance** is handled with `auto_class_weights` (CatBoost),
  `scale_pos_weight` (XGBoost), and PR-AUC as the tuning metric everywhere.
- **Population filters** (top-64 airports, top-500 tail numbers) are applied to
  the full dataset before splitting; they define the study population rather than
  using label information.
- **Why Spark *and* pandas?** Spark handles what doesn't fit comfortably in
  memory: loading the raw CSVs, the aircraft-registry join, and windowed lag
  features over millions of rows. After filtering, the modeling table is small
  enough for pandas, which CatBoost/XGBoost consume directly; GBT/RF stay in
  Spark ML end to end.

## Results

> Results are being regenerated after a methodology revision (temporal split +
> validation-tuned thresholds). Each training run writes its metrics to
> `runs/<Model>_<timestamp>/metrics.csv`; the table below is populated from the
> latest full run of `python main.py --algorithm all --trials 20`.

| Model | Precision (delayed) | Recall (delayed) | AUC-PR | AUC-ROC |
|-------|--------------------:|-----------------:|-------:|--------:|
| CatBoost | – | – | – | – |
| XGBoost | – | – | – | – |
| GBT (Spark) | – | – | – | – |
| Random Forest (Spark) | – | – | – | – |

Each run also produces a 6-panel diagnostic plot (confusion matrix, ROC, PR curve,
probability distribution, calibration curve, KS statistic) at
`runs/<Model>_<timestamp>/evaluation.png`.

## Data

Place the following files in `datasets/` (gitignored):

- `FlightData_Silver.csv` — US domestic flights with weather features, derived from
  the [BTS On-Time Performance data](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ)
  enriched with daily weather.
- `Tailnumber_lookup.csv` — [FAA Releasable Aircraft Registry](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download)
  for aircraft metadata (age, engine, model).

### Data dictionary (non-obvious columns)

| Column | Meaning |
|--------|---------|
| `DepDel15` | Label: 1 if departure delayed ≥ 15 min |
| `ppt`, `ppt_label` | Daily precipitation (mm) and its categorical bucket |
| `tavg`, `tavg_label` | Daily average temperature (°C) and its categorical bucket |
| `FrioExtremo` | Extreme-cold indicator ("extreme cold" in Spanish) |
| `IsUSHoliday` | US federal holiday indicator |
| `Prior_Block_Avg_Delay` | Avg delay at the origin airport in the *previous* departure time block (lag feature) |
| `Aircraft_Age` | Flight year minus aircraft manufacture year (FAA registry) |

## Project Structure

```
.
├── main.py                          # CLI entry point
├── util.py                          # Run folder setup, model save/load
├── requirements.txt
├── run_batch.sbatch                 # SLURM batch script (HPC cluster)
├── data/
│   ├── loader.py                    # Spark session & CSV loading
│   ├── enrichment.py                # Aircraft tail number join
│   ├── filtering.py                 # Top airports & tail numbers filter
│   ├── features.py                  # Time-block lag features & column definitions
│   └── splitting.py                 # Chronological train/val/test split
├── runners/
│   └── runners.py                   # Orchestrates train + evaluate + save per algorithm
├── ml_algorithms/
│   ├── catboost_trainer.py
│   ├── xgboost_trainer.py
│   ├── gbt_trainer.py
│   ├── rf_trainer.py
│   ├── threshold.py                 # Shared F-beta threshold tuning (single-pass sweep)
│   └── evaluation/
│       └── evaluate.py              # Test-set metrics, plots, MLflow logging
└── tests/                           # pytest suite (pure logic + Spark local mode)
```

## Setup

```bash
conda create -n flight-delay python=3.10
conda activate flight-delay
pip install -r requirements.txt
```

## Usage

```bash
# Train a single algorithm
python main.py --algorithm catboost --trials 20

# Train all algorithms
python main.py --algorithm all --trials 10

# Custom dataset path and Spark resources (e.g., on an HPC node)
python main.py --algorithm xgboost --dataset path/to/data.csv \
    --spark-cores 16 --spark-memory 40g
```

Run the test suite with:

```bash
pytest -v
```

## Run Artifacts

Each training run creates a timestamped folder under `runs/` containing:

- `metrics.csv` — test-set classification metrics (single evaluation, frozen threshold)
- `threshold_tuning.csv` — validation-tuned decision threshold and F-beta score
- `feature_importances.csv` — feature ranking
- `optuna_<model>_trials.csv` — hyperparameter search history (CatBoost/XGBoost)
- `evaluation.png` — 6-panel diagnostic plot
- `model/` — serialized model (Spark ML or joblib)
- `<Model>.log` — training log

## License

Apache 2.0 — see [LICENSE](LICENSE).
```

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs: rewrite README with methodology, data sources, and results scaffold"
```

---

### Task 14: Final verification

- [ ] **Step 1: Run the complete test suite**

Run: `pytest -v`
Expected: ALL tests pass — threshold (5), features (5), filtering (2), splitting (3), xgboost encoding (3), pandas helpers (2), spark helpers (4).

- [ ] **Step 2: Confirm no leftover references to removed functions**

Run: `grep -rn "evaluate_spark_model\|_label_encode\|train_test_split\|X_train_full" --include="*.py" .`
Expected: no matches (excluding this plan document).

- [ ] **Step 3: Review the commit log**

Run: `git log --oneline -15`
Expected: ~13 focused commits from this plan on top of the base branch.

---

## Out of scope (manual follow-ups for Diego)

These need the real datasets and hours of cluster time, so they are left as manual follow-ups:

1. **Re-run `python main.py --algorithm all --trials 20`** (locally or via `sbatch run_batch.sbatch`) and fill the Results table in `README.md` from each run's `metrics.csv`. Expect somewhat lower numbers than before — that's the leakage fix working, and the honest numbers are the defensible ones.
2. **Commit a representative `evaluation.png`** (e.g., copy the best CatBoost plot to `docs/images/evaluation_catboost.png`, un-gitignore that path) and embed it in the README's Results section.
3. Optional, for the thesis writeup: run each model with 3–5 seeds and report mean ± std to support model-comparison claims.
