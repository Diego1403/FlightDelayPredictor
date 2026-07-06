import os
import zipfile

import pytest

from data.tables import medallion_path, table_exists, read_table, write_table
from data.tables import extract_raw_zips
from data.tables import PipelineConfig, build_or_load_gold
import data.tables as tables_mod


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


@pytest.mark.parametrize("written,queried", [("csv", "parquet"), ("parquet", "csv")])
def test_table_exists_false_for_other_format(spark, tmp_path, written, queried):
    df = spark.createDataFrame([(1, "a")], ["n", "c"])
    path = os.path.join(str(tmp_path), "t")
    write_table(df, path, written)
    assert table_exists(path, written)
    assert not table_exists(path, queried)


def test_extract_raw_zips_extracts_when_missing(tmp_path):
    raw = tmp_path
    # Build a LookUpTable.zip containing LookUpTable/L_CITY_MARKET_ID.csv
    lut_zip = os.path.join(str(raw), "LookUpTable.zip")
    with zipfile.ZipFile(lut_zip, "w") as z:
        z.writestr("LookUpTable/L_CITY_MARKET_ID.csv", "Code,Description\n1,X\n")
    # Build simplemaps zip containing uscities.csv
    cities_zip = os.path.join(str(raw), "simplemaps_uscities_basicv1.90.zip")
    with zipfile.ZipFile(cities_zip, "w") as z:
        z.writestr("uscities.csv", "city,county_fips\nX,1\n")

    extract_raw_zips(str(raw))

    assert os.path.exists(os.path.join(str(raw), "LookUpTable", "L_CITY_MARKET_ID.csv"))
    assert os.path.exists(os.path.join(str(raw), "uscities.csv"))


def test_extract_raw_zips_noop_when_present(tmp_path):
    raw = tmp_path
    os.makedirs(os.path.join(str(raw), "LookUpTable"))
    open(os.path.join(str(raw), "LookUpTable", "L_CITY_MARKET_ID.csv"), "w").close()
    open(os.path.join(str(raw), "uscities.csv"), "w").close()
    # No zips present; must not raise because targets already exist
    extract_raw_zips(str(raw))


def _cfg(tmp_path, fmt="parquet", rebuild=False):
    return PipelineConfig(
        raw_dir=os.path.join(str(tmp_path), "Raw"),
        tables_dir=str(tmp_path),
        table_format=fmt,
        rebuild=rebuild,
        tail_numbers_path="unused.csv",
        max_airports=64,
        max_tail_numbers=500,
    )


def test_build_or_load_gold_uses_shortcut_when_gold_exists(spark, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    gold_path = medallion_path(cfg.tables_dir, "gold", "model_ready")
    write_table(spark.createDataFrame([(1,)], ["DepDel15"]), gold_path, cfg.table_format)

    def _boom(*a, **k):
        raise AssertionError("bronze must not run when gold exists")

    monkeypatch.setattr(tables_mod, "load_bronze_flight", _boom)
    out = build_or_load_gold(spark, cfg)
    assert out.collect()[0]["DepDel15"] == 1


def test_build_or_load_gold_builds_when_absent(spark, tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    os.makedirs(cfg.raw_dir, exist_ok=True)

    monkeypatch.setattr(tables_mod, "extract_raw_zips", lambda raw_dir: None)
    monkeypatch.setattr(tables_mod, "load_bronze_flight", lambda s, r, **k: spark.createDataFrame([(1,)], ["x"]))
    monkeypatch.setattr(tables_mod, "load_bronze_weather", lambda s, r: spark.createDataFrame([(1,)], ["x"]))
    monkeypatch.setattr(tables_mod, "load_bronze_city_market_lut", lambda s, r: spark.createDataFrame([(1,)], ["x"]))
    monkeypatch.setattr(tables_mod, "load_bronze_uscities", lambda s, r: spark.createDataFrame([(1,)], ["x"]))
    monkeypatch.setattr(tables_mod, "bronze_to_silver_flight", lambda d: d)
    monkeypatch.setattr(tables_mod, "silver_join_weather", lambda f, w, u, l: spark.createDataFrame([(7,)], ["DepDel15"]))
    monkeypatch.setattr(tables_mod, "silver_to_gold", lambda s, sp, t, a, n: spark.createDataFrame([(9,)], ["DepDel15"]))

    out = build_or_load_gold(spark, cfg)
    assert out.collect()[0]["DepDel15"] == 9
    assert table_exists(medallion_path(cfg.tables_dir, "gold", "model_ready"), cfg.table_format)
    assert table_exists(medallion_path(cfg.tables_dir, "silver", "flight_weather"), cfg.table_format)
    # all four bronze layers are persisted too
    for bronze_name in ["flight", "weather", "city_market_lut", "uscities"]:
        assert table_exists(medallion_path(cfg.tables_dir, "bronze", bronze_name), cfg.table_format)
