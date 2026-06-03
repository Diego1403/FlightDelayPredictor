import os
import zipfile

import pytest

from data.tables import medallion_path, table_exists, read_table, write_table
from data.tables import extract_raw_zips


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
