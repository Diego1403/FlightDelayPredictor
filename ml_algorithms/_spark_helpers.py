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
