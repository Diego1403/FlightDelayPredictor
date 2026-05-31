import os

import pytest

from data.tables import medallion_path, table_exists, read_table, write_table


def test_medallion_path():
    assert medallion_path("datasets", "gold", "model_ready") == os.path.join(
        "datasets", "gold", "model_ready"
    )


@pytest.mark.parametrize("fmt", ["parquet", "csv"])
def test_write_read_roundtrip(spark, tmp_path, fmt):
    df = spark.createDataFrame([(1, "a"), (2, "b")], ["n", "c"])
    path = os.path.join(str(tmp_path), "t")
    write_table(df, path, fmt)
    assert table_exists(path, fmt)
    back = read_table(spark, path, fmt).orderBy("n")
    rows = [(r["n"], r["c"]) for r in back.collect()]
    assert rows == [(1, "a"), (2, "b")]


def test_table_exists_false_for_missing(tmp_path):
    assert not table_exists(os.path.join(str(tmp_path), "nope"), "parquet")
