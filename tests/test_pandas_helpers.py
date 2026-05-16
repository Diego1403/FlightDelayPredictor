import logging

import numpy as np
import pandas as pd

from ml_algorithms._pandas_helpers import prepare_pandas_data, evaluate_and_save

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
