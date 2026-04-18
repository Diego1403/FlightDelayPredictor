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
