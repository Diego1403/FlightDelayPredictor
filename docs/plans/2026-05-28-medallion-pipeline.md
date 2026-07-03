# Medallion Data Pipeline Implementation Plan

**Goal:** Port the original Databricks ingestion/cleaning pipeline into a local, file-based bronze → silver → gold medallion pipeline that reads from `datasets/Raw`, persists every layer, and lets `main.py` skip straight to gold when it already exists.

**Architecture:** New `data/tables.py` (format-agnostic IO + orchestration), `data/bronze.py` (raw → bronze), `data/silver.py` (cleaning + weather/city enrichment), `data/gold.py` (compose existing `enrichment.py`/`filtering.py`/`features.py` into the model-ready table). `main.py` calls `build_or_load_gold(spark, cfg)` then `temporal_split` then trains. Databricks Delta/Unity-Catalog is replaced with local CSV/Parquet directories.

**Tech Stack:** PySpark 3.5 (local), `holidays`, pytest. Spec: `docs/specs/2026-05-26-medallion-pipeline-design.md`.

**CRITICAL — how to run tests:** PySpark Python workers CANNOT run on native Windows (they crash with `java.io.EOFException` — confirmed environmental, NOT a code bug). Run the suite inside WSL Ubuntu:
```
wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh -q'
```
A single file:
```
wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py -v'
```
Import check (cd inline):
```
wsl -d Ubuntu -e bash -lc 'cd /mnt/c/Users/Diego/Documents/TFG/Final_tfg_repo && ~/tfgvenv/bin/python -c "import data.tables; print(\"ok\")"'
```
`~/runtests.sh` sets JAVA_HOME/PYSPARK_PYTHON and runs pytest from the repo root. **Current baseline: 24 passed.** After the plan: 24 + new tests.

**NOTE on `holidays`:** it must be installed in the WSL venv before Task 5's tests run:
```
wsl -d Ubuntu -e bash -lc '~/tfgvenv/bin/python -m pip install -q "holidays>=0.40"'
```
Task 5 Step 0 does this.

---

## File Structure

| File | Responsibility |
|------|----------------|
| `data/tables.py` | `medallion_path`, `table_exists`, `read_table`, `write_table`, `extract_raw_zips`, `PipelineConfig`, `build_or_load_gold` |
| `data/bronze.py` | `FLIGHT_SCHEMA`, `WEATHER_SCHEMA`, `load_bronze_flight`, `load_bronze_weather`, `load_bronze_city_market_lut`, `load_bronze_uscities` |
| `data/silver.py` | `bronze_to_silver_flight`, `silver_join_weather`, `_is_us_holiday` |
| `data/gold.py` | `silver_to_gold` |
| `data/features.py` | (modify) `get_model_dataframe` keeps `Year` |
| `main.py` | (rewrite) wire `build_or_load_gold` + new CLI |
| `run_batch.sbatch`, `requirements.txt`, `README.md` | (modify) |

---

### Task 1: `data/tables.py` — format-agnostic IO

**Files:**
- Create: `data/tables.py`
- Test: `tests/test_tables.py`

- [ ] **Step 1: Write failing tests.** Create `tests/test_tables.py`:

```python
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
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py -v'`
Expected: FAIL `ModuleNotFoundError: No module named 'data.tables'`.

- [ ] **Step 3: Implement `data/tables.py`** (this task's portion only):

```python
import logging
import os

logger = logging.getLogger(__name__)

def medallion_path(tables_dir, layer, name):
    """Path to a medallion table, e.g. datasets/gold/model_ready."""
    return os.path.join(tables_dir, layer, name)

def table_exists(path, fmt):
    """True if a Spark-written table directory with a _SUCCESS marker exists."""
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "_SUCCESS"))

def write_table(df, path, fmt):
    """Persist a DataFrame as csv or parquet, overwriting any existing table."""
    writer = df.write.mode("overwrite").format(fmt)
    if fmt == "csv":
        writer = writer.option("header", "true")
    writer.save(path)
    logger.info(f"Wrote {fmt} table to {path}")

def read_table(spark, path, fmt):
    """Read a csv or parquet table written by write_table."""
    reader = spark.read.format(fmt)
    if fmt == "csv":
        reader = reader.option("header", "true").option("inferSchema", "true")
    return reader.load(path)
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py -v'`
Expected: PASS (4 test cases: medallion_path, 2× roundtrip, missing).

- [ ] **Step 5: Commit.**
```bash
git add data/tables.py tests/test_tables.py
git commit -m "feat: add format-agnostic medallion table IO helpers"
```

---

### Task 2: `data/tables.py` — auto-extract raw zips

**Files:**
- Modify: `data/tables.py`
- Test: `tests/test_tables.py`

- [ ] **Step 1: Append failing test** to `tests/test_tables.py`:

```python
import zipfile

from data.tables import extract_raw_zips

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
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py::test_extract_raw_zips_extracts_when_missing -v'`
Expected: FAIL `cannot import name 'extract_raw_zips'`.

- [ ] **Step 3: Add to `data/tables.py`** (add `import zipfile` at top with the other imports):

```python
import zipfile

def extract_raw_zips(raw_dir):
    """Extract the two raw archives into raw_dir if their CSVs are not present.

    LookUpTable.zip -> LookUpTable/L_CITY_MARKET_ID.csv (and siblings)
    simplemaps_uscities_basicv1.90.zip -> uscities.csv
    """
    lut_csv = os.path.join(raw_dir, "LookUpTable", "L_CITY_MARKET_ID.csv")
    lut_zip = os.path.join(raw_dir, "LookUpTable.zip")
    if not os.path.exists(lut_csv) and os.path.exists(lut_zip):
        logger.info(f"Extracting {lut_zip}")
        with zipfile.ZipFile(lut_zip) as z:
            z.extractall(raw_dir)

    cities_csv = os.path.join(raw_dir, "uscities.csv")
    cities_zip = os.path.join(raw_dir, "simplemaps_uscities_basicv1.90.zip")
    if not os.path.exists(cities_csv) and os.path.exists(cities_zip):
        logger.info(f"Extracting uscities.csv from {cities_zip}")
        with zipfile.ZipFile(cities_zip) as z:
            z.extract("uscities.csv", raw_dir)
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py -v'`
Expected: PASS (all, incl. 2 new).

- [ ] **Step 5: Commit.**
```bash
git add data/tables.py tests/test_tables.py
git commit -m "feat: auto-extract raw LookUpTable and uscities archives"
```

---

### Task 3: `data/bronze.py` — raw → bronze readers

**Files:**
- Create: `data/bronze.py`
- Test: `tests/test_bronze.py`

- [ ] **Step 1: Write failing tests.** Create `tests/test_bronze.py`:

```python
import os

from data.bronze import (
    load_bronze_flight, load_bronze_weather,
    load_bronze_city_market_lut, load_bronze_uscities,
)

def _write(path, text):
    with open(path, "w", newline="") as f:
        f.write(text)

def test_load_bronze_flight_applies_schema_and_date(spark, tmp_path):
    raw = str(tmp_path)
    # Header uses BTS "Reporting" names; schema renames positionally to "Operating".
    header = ("Year,Quarter,Month,DayofMonth,DayOfWeek,FlightDate,"
              "DOT_ID_Reporting_Airline,Tail_Number,Flight_Number_Reporting_Airline,"
              "OriginAirportID,OriginCityMarketID,DestAirportID,DestCityMarketID,"
              "CRSDepTime,DepDelayMinutes,DepDel15,DepartureDelayGroups,DepTimeBlk,"
              "CRSArrTime,ArrDelayMinutes,ArrDel15,ArrivalDelayGroups,ArrTimeBlk,"
              "Cancelled,CancellationCode,CRSElapsedTime,ActualElapsedTime,Distance,"
              "DistanceGroup,CarrierDelay,WeatherDelay,NASDelay,SecurityDelay,LateAircraftDelay")
    row = ("2023,1,1,15,7,2023-01-15,20304,N1,100,10140,30001,11292,30002,"
           "0800,5.0,0,0,0800-0859,1000,3.0,0,0,1000-1059,0.0,,120.0,118.0,500,"
           "2,0.0,0.0,0.0,,")
    _write(os.path.join(raw, "2023.csv"), header + "\n" + row + "\n")

    df = load_bronze_flight(spark, raw, years=[2023])
    assert df.count() == 1
    r = df.collect()[0]
    assert r["DOT_ID_Operating_Airline"] == "20304"  # renamed by schema
    assert str(r["FlightDate"]) == "2023-01-15"       # converted to date

def test_load_bronze_city_market_lut_extracts_city_state(spark, tmp_path):
    raw = str(tmp_path)
    os.makedirs(os.path.join(raw, "LookUpTable"))
    _write(os.path.join(raw, "LookUpTable", "L_CITY_MARKET_ID.csv"),
           'Code,Description\n30001,"Albuquerque, NM"\n99999,"NoState"\n')
    df = load_bronze_city_market_lut(spark, raw)
    rows = {r["Code"]: (r["City"], r["State"]) for r in df.collect()}
    assert rows == {30001: ("Albuquerque", "NM")}  # NoState row dropped

def test_load_bronze_uscities_selects_city_fips(spark, tmp_path):
    raw = str(tmp_path)
    _write(os.path.join(raw, "uscities.csv"),
           "city,county_fips,other\nAlbuquerque,35001,z\n")
    df = load_bronze_uscities(spark, raw)
    assert set(df.columns) == {"city", "county_fips"}
    assert df.collect()[0]["county_fips"] == 35001

def test_load_bronze_weather_applies_schema(spark, tmp_path):
    raw = str(tmp_path)
    _write(os.path.join(raw, "weater_data.csv"),
           "st_abb,st_code,county_name,fips,date,stability,tavg,ppt\n"
           "NM,35,Bernalillo,35001,20230115,stable,20.4,5.2\n")
    df = load_bronze_weather(spark, raw)
    r = df.collect()[0]
    assert r["fips"] == 35001 and r["tavg"] == 20.4
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_bronze.py -v'`
Expected: FAIL `ModuleNotFoundError: No module named 'data.bronze'`.

- [ ] **Step 3: Implement `data/bronze.py`:**

```python
import logging
import os

from pyspark.sql.types import (
    StructType, StructField, IntegerType, StringType, DoubleType,
)
from pyspark.sql.functions import col, to_date, regexp_extract

logger = logging.getLogger(__name__)

FLIGHT_SCHEMA = StructType([
    StructField("Year", IntegerType(), True),
    StructField("Quarter", IntegerType(), True),
    StructField("Month", IntegerType(), True),
    StructField("DayofMonth", IntegerType(), True),
    StructField("DayOfWeek", IntegerType(), True),
    StructField("FlightDate", StringType(), True),
    StructField("DOT_ID_Operating_Airline", StringType(), True),
    StructField("Tail_Number", StringType(), True),
    StructField("Flight_Number_Operating_Airline", StringType(), True),
    StructField("OriginAirportID", IntegerType(), True),
    StructField("OriginCityMarketID", IntegerType(), True),
    StructField("DestAirportID", IntegerType(), True),
    StructField("DestCityMarketID", StringType(), True),
    StructField("CRSDepTime", StringType(), True),
    StructField("DepDelayMinutes", DoubleType(), True),
    StructField("DepDel15", StringType(), True),
    StructField("DepartureDelayGroups", StringType(), True),
    StructField("DepTimeBlk", StringType(), True),
    StructField("CRSArrTime", StringType(), True),
    StructField("ArrDelayMinutes", DoubleType(), True),
    StructField("ArrDel15", StringType(), True),
    StructField("ArrivalDelayGroups", StringType(), True),
    StructField("ArrTimeBlk", StringType(), True),
    StructField("Cancelled", DoubleType(), True),
    StructField("CancellationCode", StringType(), True),
    StructField("CRSElapsedTime", DoubleType(), True),
    StructField("ActualElapsedTime", DoubleType(), True),
    StructField("Distance", StringType(), True),
    StructField("DistanceGroup", StringType(), True),
    StructField("CarrierDelay", DoubleType(), True),
    StructField("WeatherDelay", DoubleType(), True),
    StructField("NASDelay", DoubleType(), True),
    StructField("SecurityDelay", StringType(), True),
    StructField("LateAircraftDelay", StringType(), True),
])

WEATHER_SCHEMA = StructType([
    StructField("st_abb", StringType(), True),
    StructField("st_code", IntegerType(), True),
    StructField("county_name", StringType(), True),
    StructField("fips", IntegerType(), True),
    StructField("date", IntegerType(), True),
    StructField("stability", StringType(), True),
    StructField("tavg", DoubleType(), True),
    StructField("ppt", DoubleType(), True),
])

def load_bronze_flight(spark, raw_dir, years=range(2021, 2026)):
    """Read yearly flight CSVs with the explicit schema and union them.

    A supplied schema + header=True renames BTS 'Reporting' columns to
    'Operating' positionally. FlightDate is parsed to a DateType.
    """
    dfs = []
    for year in years:
        path = os.path.join(raw_dir, f"{year}.csv")
        logger.info(f"Reading bronze flight: {path}")
        dfs.append(
            spark.read.option("header", True).schema(FLIGHT_SCHEMA).csv(path)
        )
    df = dfs[0]
    for other in dfs[1:]:
        df = df.unionByName(other)
    return df.withColumn("FlightDate", to_date(col("FlightDate"), "yyyy-MM-dd"))

def load_bronze_weather(spark, raw_dir):
    path = os.path.join(raw_dir, "weater_data.csv")
    logger.info(f"Reading bronze weather: {path}")
    return spark.read.option("header", True).schema(WEATHER_SCHEMA).csv(path)

def load_bronze_city_market_lut(spark, raw_dir):
    """Read the city-market lookup and extract City/State from Description."""
    path = os.path.join(raw_dir, "LookUpTable", "L_CITY_MARKET_ID.csv")
    logger.info(f"Reading bronze city-market LUT: {path}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(path)
    df = (df
          .withColumn("City", regexp_extract("Description", r"([^,]+),", 1))
          .withColumn("State", regexp_extract("Description", r",\s*([A-Z]{2})", 1)))
    return df.filter(col("State") != "")

def load_bronze_uscities(spark, raw_dir):
    """Read uscities and keep only city and county_fips."""
    path = os.path.join(raw_dir, "uscities.csv")
    logger.info(f"Reading bronze uscities: {path}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(path)
    return df.select("city", "county_fips")
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_bronze.py -v'`
Expected: PASS (4 tests).

- [ ] **Step 5: Commit.**
```bash
git add data/bronze.py tests/test_bronze.py
git commit -m "feat: add bronze raw ingestion (flight/weather/city-market/uscities)"
```

---

### Task 4: `data/silver.py` — flight cleaning (bronze → silver)

**Files:**
- Create: `data/silver.py`
- Test: `tests/test_silver.py`

- [ ] **Step 1: Write failing test.** Create `tests/test_silver.py`:

```python
from data.silver import bronze_to_silver_flight

def _flight_row(**over):
    base = {
        "Year": 2023, "Quarter": 1, "Month": 1, "DayofMonth": 15, "DayOfWeek": 7,
        "FlightDate": "2023-01-15", "DOT_ID_Operating_Airline": "20304",
        "Tail_Number": "N1", "Flight_Number_Operating_Airline": "100",
        "OriginAirportID": 10140, "OriginCityMarketID": 30001, "DestAirportID": 11292,
        "DestCityMarketID": "30002", "CRSDepTime": "800", "DepDelayMinutes": 0.0,
        "DepDel15": "0", "DepartureDelayGroups": "0", "DepTimeBlk": "0800-0859",
        "CRSArrTime": "1000", "ArrDelayMinutes": 3.0, "ArrDel15": "0",
        "ArrivalDelayGroups": "0", "ArrTimeBlk": "1000-1059", "Cancelled": 0.0,
        "CancellationCode": None, "CRSElapsedTime": 120.0, "ActualElapsedTime": 118.0,
        "Distance": "500", "DistanceGroup": "2", "CarrierDelay": None,
        "WeatherDelay": None, "NASDelay": None, "SecurityDelay": "0",
        "LateAircraftDelay": "0",
    }
    base.update(over)
    return base

def test_cleaning_drops_cancelled_and_arrival_cols(spark):
    rows = [_flight_row(), _flight_row(Cancelled=1.0, CRSDepTime="900")]
    df = spark.createDataFrame([tuple(r.values()) for r in rows], list(rows[0].keys()))
    out = bronze_to_silver_flight(df)

    assert out.count() == 1  # cancelled row removed
    for dropped in ["ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
                    "CancellationCode", "Cancelled"]:
        assert dropped not in out.columns

def test_cleaning_fills_null_delay_when_no_departure_delay(spark):
    r = _flight_row(DepDelayMinutes=0.0, CarrierDelay=None, WeatherDelay=None,
                    NASDelay=None)
    df = spark.createDataFrame([tuple(r.values())], list(r.keys()))
    out = bronze_to_silver_flight(df).collect()[0]
    assert out["CarrierDelay"] == 0
    assert out["WeatherDelay"] == 0
    assert out["NASDelay"] == 0
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_silver.py -v'`
Expected: FAIL `ModuleNotFoundError: No module named 'data.silver'`.

- [ ] **Step 3: Implement `bronze_to_silver_flight` in `data/silver.py`:**

```python
import logging

from pyspark.sql import functions as F
from pyspark.sql.functions import col, when
from pyspark.sql.types import IntegerType, FloatType

logger = logging.getLogger(__name__)

_INT_COLUMNS = [
    "DOT_ID_Operating_Airline", "Flight_Number_Operating_Airline", "DestCityMarketID",
    "CRSDepTime", "DepDelayMinutes", "DepartureDelayGroups", "DepDel15", "CRSArrTime",
    "ArrDelayMinutes", "ArrivalDelayGroups", "ArrDel15", "Cancelled", "CRSElapsedTime",
    "ActualElapsedTime", "Distance", "DistanceGroup", "CarrierDelay", "WeatherDelay",
    "NASDelay", "SecurityDelay", "LateAircraftDelay",
]

_DELAY_COLUMNS = [
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]

def bronze_to_silver_flight(df):
    """Clean the bronze flight table: cast numerics, zero-fill absent delay
    components, drop cancelled flights and arrival-only columns, drop nulls."""
    df = df.filter(col("CRSDepTime").isNotNull())

    for name in _INT_COLUMNS:
        df = df.withColumn(name, col(name).cast(FloatType()).cast(IntegerType()))

    for name in _DELAY_COLUMNS:
        df = df.withColumn(
            name,
            when((col(name).isNull()) & (col("DepDelayMinutes") == 0), 0).otherwise(col(name)),
        )

    df = df.filter(col("Cancelled") != 1)
    df = df.drop("ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
                 "CancellationCode", "Cancelled")
    return df.na.drop()
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_silver.py -v'`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit.**
```bash
git add data/silver.py tests/test_silver.py
git commit -m "feat: add bronze->silver flight cleaning"
```

---

### Task 5: `data/silver.py` — weather/city join + labels + holidays

**Files:**
- Modify: `data/silver.py`
- Test: `tests/test_silver.py`

- [ ] **Step 0: Install `holidays` in the WSL venv.**
`wsl -d Ubuntu -e bash -lc '~/tfgvenv/bin/python -m pip install -q "holidays>=0.40" && echo installed'`
Expected: `installed`.

- [ ] **Step 1: Append failing tests** to `tests/test_silver.py`:

```python
from data.silver import silver_join_weather, _is_us_holiday

def test_is_us_holiday_helper():
    assert _is_us_holiday(20230101) == 1   # New Year's Day
    assert _is_us_holiday(20230103) == 0   # ordinary Tuesday
    assert _is_us_holiday(None) == 0

def test_silver_join_weather_full_chain(spark):
    import datetime
    flight_cols = ["Year", "Month", "DayofMonth", "OriginCityMarketID", "FlightDate",
                   "OriginAirportID", "DepDel15"]
    flight = spark.createDataFrame(
        [(2023, 1, 15, 30001, datetime.date(2023, 1, 15), 10140, 0)], flight_cols
    )
    weather = spark.createDataFrame(
        [("NM", 35, "Bernalillo", 35001, 20230115, "stable", 20.4, 5.2)],
        ["st_abb", "st_code", "county_name", "fips", "date", "stability", "tavg", "ppt"],
    )
    uscities = spark.createDataFrame([("Albuquerque", 35001)], ["city", "county_fips"])
    lut = spark.createDataFrame(
        [(30001, "Albuquerque, NM", "Albuquerque", "NM")],
        ["Code", "Description", "City", "State"],
    )

    out = silver_join_weather(flight, weather, uscities, lut)
    assert out.count() == 1
    r = out.collect()[0]
    assert r["City"] == "Albuquerque"
    assert r["tavg"] == 20 and r["ppt"] == 5       # rounded to int
    assert r["ppt_label"] == 2 and r["tavg_label"] == 5   # (v/5)+1
    assert r["FrioExtremo"] == 0                    # tavg 20 not < -5
    assert r["FlightDate"] == 20230115             # date -> int yyyyMMdd
    assert r["IsUSHoliday"] == 0                    # Jan 15 2023 not a federal holiday
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_silver.py -v'`
Expected: FAIL `cannot import name 'silver_join_weather'`.

- [ ] **Step 3: Add to `data/silver.py`** (append; add imports `from datetime import datetime` and `import holidays` at the top of the file):

```python
from datetime import datetime

import holidays

from pyspark.sql.functions import round as spark_round, date_format, lit, to_date, udf
from pyspark.sql.types import IntegerType

_US_HOLIDAYS = holidays.US()

def _is_us_holiday(flight_date_int):
    """1 if the yyyyMMdd integer date is a US federal holiday, else 0."""
    try:
        date_obj = datetime.strptime(str(flight_date_int), "%Y%m%d").date()
        return 1 if date_obj in _US_HOLIDAYS else 0
    except Exception:
        return 0

_is_us_holiday_udf = udf(_is_us_holiday, IntegerType())

def silver_join_weather(flight_df, weather_df, uscities_df, city_market_lut_df):
    """Join cleaned flights with weather (via county fips + city-market LUT),
    add weather labels, FrioExtremo, and IsUSHoliday. Returns the model-input
    silver table (== the historical FlightData_Silver)."""
    uscities_df = uscities_df.select("city", "county_fips").withColumnRenamed("city", "CityAux")

    weather_df = weather_df.join(
        uscities_df, weather_df.fips == uscities_df.county_fips, "inner"
    ).drop("county_fips", "st_code", "county_name", "stability")

    weather_df = weather_df.withColumn("date_formatted", to_date(col("date"), "yyyyMMdd"))

    weather_df = city_market_lut_df.join(
        weather_df, city_market_lut_df.City == weather_df.CityAux, "inner"
    ).drop("Description", "fips", "date")

    weather_df = weather_df.dropDuplicates(["Code", "date_formatted"])

    flight_df = flight_df.join(
        weather_df,
        (flight_df.OriginCityMarketID == weather_df.Code)
        & (flight_df.FlightDate == weather_df.date_formatted),
        "inner",
    ).drop("date_formatted")
    flight_df = flight_df.drop("CityAux", "Code")

    flight_df = (flight_df
        .withColumn("tavg", spark_round(col("tavg")).cast("int"))
        .withColumn("ppt", spark_round(col("ppt")).cast("int")))
    flight_df = flight_df.withColumn(
        "FlightDate", date_format(col("FlightDate"), "yyyyMMdd").cast("int")
    )
    flight_df = flight_df.dropna()

    interval_size = 5
    flight_df = flight_df.withColumn("ppt_label", ((col("ppt") / interval_size) + 1).cast("int"))
    flight_df = flight_df.withColumn("tavg_label", ((col("tavg") / interval_size) + 1).cast("int"))
    flight_df = flight_df.withColumn("FrioExtremo", when(col("tavg") < -5, lit(1)).otherwise(0))
    flight_df = flight_df.withColumn("IsUSHoliday", _is_us_holiday_udf(col("FlightDate")))
    return flight_df
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_silver.py -v'`
Expected: PASS (4 tests total in file).

- [ ] **Step 5: Commit.**
```bash
git add data/silver.py tests/test_silver.py
git commit -m "feat: add silver weather/city join, labels, and US-holiday flag"
```

---

### Task 6: `data/features.py` — retain `Year` for temporal split

**Files:**
- Modify: `data/features.py:71`
- Test: `tests/test_features.py`

- [ ] **Step 1: Add a failing assertion.** Append to `tests/test_features.py`:

```python
def test_get_model_dataframe_retains_year(spark):
    pdf = pd.DataFrame([_model_row()])
    df = spark.createDataFrame(pdf)
    result = get_model_dataframe(df)
    assert "Year" in result.columns      # needed by temporal_split
    assert "YEAR MFR" not in result.columns  # aircraft raw col still dropped
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_features.py::test_get_model_dataframe_retains_year -v'`
Expected: FAIL — `Year` currently dropped, assertion fails.

- [ ] **Step 3: Modify `data/features.py`.** Change the line:

```python
    df_model = df_model.drop("YEAR MFR", "Year")
```
to:
```python
    df_model = df_model.drop("YEAR MFR")
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_features.py -v'`
Expected: PASS (all, incl. the new test; `test_get_model_dataframe_logs_dropped_rows` still passes).

- [ ] **Step 5: Commit.**
```bash
git add data/features.py tests/test_features.py
git commit -m "fix: keep Year in model dataframe so temporal_split can order by date"
```

---

### Task 7: `data/gold.py` — silver → model-ready gold

**Files:**
- Create: `data/gold.py`
- Test: `tests/test_gold.py`

- [ ] **Step 1: Write failing test.** Create `tests/test_gold.py`:

```python
from data.gold import silver_to_gold

def _silver_row(**over):
    base = {
        "Year": 2023, "Month": 1, "Quarter": 1, "DayofMonth": 15, "DayOfWeek": 7,
        "FlightDate": 20230115, "DepTimeBlk": "0800-0859", "ArrTimeBlk": "1000-1059",
        "City": "Albuquerque", "DOT_ID_Operating_Airline": 20304,
        "OriginAirportID": 10140, "DestAirportID": 11292, "DistanceGroup": 2,
        "Distance": 500, "Tail_Number": "N1", "DepDelayMinutes": 0,
        "DepDel15": 0, "tavg": 20, "ppt": 5, "ppt_label": 2, "tavg_label": 5,
        "FrioExtremo": 0, "IsUSHoliday": 0,
    }
    base.update(over)
    return base

def test_silver_to_gold_builds_model_columns(spark, tmp_path):
    # Two tail numbers so filtering keeps at least one; single airport pair.
    rows = [_silver_row(Tail_Number="N1"), _silver_row(Tail_Number="N1", DayofMonth=16)]
    silver = spark.createDataFrame([tuple(r.values()) for r in rows], list(rows[0].keys()))

    # Minimal tail-number lookup CSV (N-NUMBER without the leading N).
    import os
    tail_path = os.path.join(str(tmp_path), "tails.csv")
    with open(tail_path, "w", newline="") as f:
        f.write("N-NUMBER,YEAR MFR,MFR MDL CODE,ENG MFR MDL,TYPE ENGINE\n")
        f.write("1,2010,ABC,ENG1,5\n")

    gold = silver_to_gold(silver, spark, tail_path, max_airports=64, max_tail_numbers=500)
    cols = set(gold.columns)
    for expected in ["DepDel15", "Aircraft_Age", "Prior_Block_Avg_Delay",
                     "TYPE ENGINE", "Year", "City", "tavg"]:
        assert expected in cols
    assert gold.count() >= 1
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_gold.py -v'`
Expected: FAIL `ModuleNotFoundError: No module named 'data.gold'`.

- [ ] **Step 3: Implement `data/gold.py`:**

```python
import logging

from data.enrichment import enrich_with_aircraft_data
from data.filtering import filter_top_airports, filter_top_tail_numbers
from data.features import add_prior_block_features, get_model_dataframe

logger = logging.getLogger(__name__)

def silver_to_gold(silver_df, spark, tail_numbers_path, max_airports=64, max_tail_numbers=500):
    """Turn the joined silver table into the model-ready gold table:
    aircraft enrichment -> top airport/tail filtering -> prior-block lag
    features -> final model column selection (Year retained for splitting)."""
    df = enrich_with_aircraft_data(silver_df, spark, tail_numbers_path)
    df = filter_top_airports(df, n=max_airports)
    df = filter_top_tail_numbers(df, n=max_tail_numbers)
    df = add_prior_block_features(df)
    return get_model_dataframe(df)
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_gold.py -v'`
Expected: PASS.

- [ ] **Step 5: Commit.**
```bash
git add data/gold.py tests/test_gold.py
git commit -m "feat: add silver->gold model-ready table build"
```

---

### Task 8: `data/tables.py` — PipelineConfig + build_or_load_gold

**Files:**
- Modify: `data/tables.py`
- Test: `tests/test_tables.py`

- [ ] **Step 1: Append failing tests** to `tests/test_tables.py`:

```python
from data.tables import PipelineConfig, build_or_load_gold
import data.tables as tables_mod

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
```

- [ ] **Step 2: Run, verify fail.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py::test_build_or_load_gold_builds_when_absent -v'`
Expected: FAIL `cannot import name 'PipelineConfig'`.

- [ ] **Step 3: Add to `data/tables.py`.** Add `from dataclasses import dataclass` at the top, and the bronze/silver/gold imports plus the config and orchestrator:

```python
from dataclasses import dataclass

from data.bronze import (
    load_bronze_flight, load_bronze_weather,
    load_bronze_city_market_lut, load_bronze_uscities,
)
from data.silver import bronze_to_silver_flight, silver_join_weather
from data.gold import silver_to_gold

@dataclass
class PipelineConfig:
    raw_dir: str
    tables_dir: str
    table_format: str
    rebuild: bool
    tail_numbers_path: str
    max_airports: int
    max_tail_numbers: int

def _load_or_build(spark, cfg, layer, name, build_fn):
    path = medallion_path(cfg.tables_dir, layer, name)
    if not cfg.rebuild and table_exists(path, cfg.table_format):
        logger.info(f"{layer}/{name} table exists; loading.")
        return read_table(spark, path, cfg.table_format)
    df = build_fn()
    write_table(df, path, cfg.table_format)
    return df

def build_or_load_gold(spark, cfg):
    """Return the gold table. If it exists (and not cfg.rebuild), load it
    directly; otherwise build bronze -> silver -> gold, persisting each layer."""
    gold_path = medallion_path(cfg.tables_dir, "gold", "model_ready")
    if not cfg.rebuild and table_exists(gold_path, cfg.table_format):
        logger.info(f"Gold table found at {gold_path}; skipping bronze/silver build.")
        return read_table(spark, gold_path, cfg.table_format)

    logger.info("No gold table (or --rebuild): building medallion from raw.")
    extract_raw_zips(cfg.raw_dir)

    silver_path = medallion_path(cfg.tables_dir, "silver", "flight_weather")
    if not cfg.rebuild and table_exists(silver_path, cfg.table_format):
        logger.info("Silver table exists; loading (skipping bronze).")
        silver = read_table(spark, silver_path, cfg.table_format)
    else:
        flight_b = _load_or_build(spark, cfg, "bronze", "flight",
                                  lambda: load_bronze_flight(spark, cfg.raw_dir))
        weather_b = _load_or_build(spark, cfg, "bronze", "weather",
                                   lambda: load_bronze_weather(spark, cfg.raw_dir))
        lut_b = _load_or_build(spark, cfg, "bronze", "city_market_lut",
                               lambda: load_bronze_city_market_lut(spark, cfg.raw_dir))
        uscities_b = _load_or_build(spark, cfg, "bronze", "uscities",
                                    lambda: load_bronze_uscities(spark, cfg.raw_dir))
        silver = silver_join_weather(
            bronze_to_silver_flight(flight_b), weather_b, uscities_b, lut_b
        )
        write_table(silver, silver_path, cfg.table_format)

    gold = silver_to_gold(
        silver, spark, cfg.tail_numbers_path, cfg.max_airports, cfg.max_tail_numbers
    )
    write_table(gold, gold_path, cfg.table_format)
    return gold
```

- [ ] **Step 4: Run, verify pass.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh tests/test_tables.py -v'`
Expected: PASS (all, incl. 2 new).

- [ ] **Step 5: Commit.**
```bash
git add data/tables.py tests/test_tables.py
git commit -m "feat: add PipelineConfig and build_or_load_gold medallion orchestrator"
```

---

### Task 9: Add `holidays` to requirements

**Files:**
- Modify: `requirements.txt`

- [ ] **Step 1: Add the dependency.** Insert `holidays>=0.40` into `requirements.txt` after the `optuna>=3.4` line:

```
optuna>=3.4
holidays>=0.40
scikit-learn>=1.3
```

- [ ] **Step 2: Verify install resolves in WSL** (already installed in Task 5; confirm):
`wsl -d Ubuntu -e bash -lc '~/tfgvenv/bin/python -c "import holidays; print(holidays.__name__)"'`
Expected: `holidays`.

- [ ] **Step 3: Commit.**
```bash
git add requirements.txt
git commit -m "build: add holidays dependency for IsUSHoliday feature"
```

---

### Task 10: Rewire `main.py` + SLURM script

**Files:**
- Modify: `main.py`
- Modify: `run_batch.sbatch`

- [ ] **Step 1: Replace the ENTIRE contents of `main.py` with:**

```python
"""Flight Delay Prediction - ML Training Pipeline"""
import argparse
import logging

from data.loader import create_spark
from data.features import get_feature_columns
from data.splitting import temporal_split
from data.tables import PipelineConfig, build_or_load_gold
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
    parser.add_argument("--raw-dir", default="datasets/Raw",
                        help="Directory of raw source data (default: datasets/Raw)")
    parser.add_argument("--tables-dir", default="datasets",
                        help="Directory for medallion tables (default: datasets)")
    parser.add_argument("--table-format", choices=["parquet", "csv"], default="parquet",
                        help="Storage format for medallion tables (default: parquet)")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force a full bronze->silver->gold rebuild")
    parser.add_argument("--tail-numbers", default="datasets/Raw/Tailnumber_lookup.csv",
                        help="Path to the FAA tail number lookup CSV")
    parser.add_argument("--max-airports", type=int, default=64,
                        help="Keep flights among the top-N origin & dest airports (default: 64)")
    parser.add_argument("--max-tail-numbers", type=int, default=500,
                        help="Keep flights among the top-N tail numbers (default: 500)")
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

    cfg = PipelineConfig(
        raw_dir=args.raw_dir,
        tables_dir=args.tables_dir,
        table_format=args.table_format,
        rebuild=args.rebuild,
        tail_numbers_path=args.tail_numbers,
        max_airports=args.max_airports,
        max_tail_numbers=args.max_tail_numbers,
    )

    # Bronze -> Silver -> Gold (or load gold directly if it already exists)
    gold_df = build_or_load_gold(spark, cfg).cache()
    logger.info(f"Gold rows: {gold_df.count()}")

    # Chronological split: train on the past, test on the future
    train_df, val_df, test_df = temporal_split(gold_df)
    train_df = train_df.cache()
    val_df = val_df.cache()
    test_df = test_df.cache()
    logger.info(
        f"Split rows - train: {train_df.count()}, val: {val_df.count()}, test: {test_df.count()}"
    )

    cat_cols, num_cols = get_feature_columns()
    label_col = "DepDel15"

    algos = ALGORITHMS if args.algorithm == "all" else {args.algorithm: ALGORITHMS[args.algorithm]}
    for name, runner in algos.items():
        logger.info(f"===== Running {name} =====")
        runner(cat_cols, num_cols, label_col, (train_df, val_df, test_df), n_trials=args.trials)

    spark.stop()

if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Update `run_batch.sbatch`** to build the medallion in CSV. Replace the last line:

```bash
srun --export=ALL python main.py --algorithm all --trials 20 --spark-cores 16 --spark-memory 40g
```
with:
```bash
srun --export=ALL python main.py --algorithm all --trials 20 --spark-cores 16 --spark-memory 40g --table-format csv
```

- [ ] **Step 3: Verify imports + full suite.**
`wsl -d Ubuntu -e bash -lc 'cd /mnt/c/Users/Diego/Documents/TFG/Final_tfg_repo && ~/tfgvenv/bin/python -c "import main; print(\"import ok\")"'`
Expected: `import ok`.
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh -q'`
Expected: all tests pass (24 baseline + Task 1-8 additions).

- [ ] **Step 4: Commit.**
```bash
git add main.py run_batch.sbatch
git commit -m "refactor: enter pipeline via medallion gold table; add pipeline CLI flags"
```

---

### Task 11: README — raw schema, medallion, format, caps, RFE summary

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Replace the `## Data` section of `README.md`** (from the `## Data` heading through the end of the "Data dictionary" table) with:

````markdown
## Data

The pipeline builds a **bronze → silver → gold** medallion from raw sources in
`datasets/Raw/`. Each layer is persisted under `datasets/{bronze,silver,gold}/`.
`main.py` loads the gold table directly when it already exists and only rebuilds from
bronze when gold is missing (or `--rebuild` is passed).

### Required raw inputs (`datasets/Raw/`)

| File | Required columns |
|------|------------------|
| `2021.csv` … `2025.csv` (BTS On-Time) | `Year, Quarter, Month, DayofMonth, DayOfWeek, FlightDate, DOT_ID_Reporting_Airline, Tail_Number, Flight_Number_Reporting_Airline, OriginAirportID, OriginCityMarketID, DestAirportID, DestCityMarketID, CRSDepTime, DepDelayMinutes, DepDel15, DepartureDelayGroups, DepTimeBlk, CRSArrTime, ArrDelayMinutes, ArrDel15, ArrivalDelayGroups, ArrTimeBlk, Cancelled, CancellationCode, CRSElapsedTime, ActualElapsedTime, Distance, DistanceGroup, CarrierDelay, WeatherDelay, NASDelay, SecurityDelay, LateAircraftDelay` |
| `weater_data.csv` | `st_abb, st_code, county_name, fips, date` (int `yyyyMMdd`)`, stability, tavg, ppt` |
| `LookUpTable.zip` → `LookUpTable/L_CITY_MARKET_ID.csv` | `Code, Description` |
| `simplemaps_uscities_basicv1.90.zip` → `uscities.csv` | `city, county_fips` |
| `Tailnumber_lookup.csv` (FAA registry) | `N-NUMBER, YEAR MFR, MFR MDL CODE, ENG MFR MDL, TYPE ENGINE` |

The two `.zip` inputs are auto-extracted into `datasets/Raw/` on first run.

### Medallion layers

- **Bronze** — raw flights (2021–2025 unioned under a fixed schema), weather, the
  city-market lookup (with `City`/`State` parsed out), and US cities.
- **Silver** — cleaned flights (typed, cancelled flights removed, absent delay
  components zero-filled) joined with weather/city data, plus `ppt_label`,
  `tavg_label`, `FrioExtremo`, and `IsUSHoliday`.
- **Gold** — the model-ready table: silver + aircraft enrichment (from the FAA
  registry) + top-airport/tail filtering + `Prior_Block_Avg_Delay` + `Aircraft_Age`.
  This is what the models train on.

### Table format

`--table-format` chooses `parquet` (default) or `csv`. The project's runs use CSV
(`--table-format csv`, as in `run_batch.sbatch`).

### Study population (configurable)

Gold is filtered to a focused population: the **top `--max-airports`** origin/destination
airports (default 64) and **top `--max-tail-numbers`** tail numbers (default 500). These
caps are applied while building gold — changing them requires `--rebuild` because the
`Prior_Block_Avg_Delay` lag feature is computed on the filtered population.

### Feature selection

The gold feature set was chosen from an offline study (archived in
`FeatureSelection.zip`): a `UnivariateFeatureSelector` (ANOVA/χ²) over one-hot-encoded
candidates plus a RandomForest importance ranking on a 10% sample of silver. The most
predictive temporal, route, weather, and aircraft attributes were retained; low-signal
raw BTS columns (e.g. arrival-side and cancellation fields) were dropped in the
silver-cleaning step. The study itself is not part of the runtime pipeline.

### Data dictionary (non-obvious columns)

| Column | Meaning |
|--------|---------|
| `DepDel15` | Label: 1 if departure delayed ≥ 15 min |
| `ppt`, `ppt_label` | Daily precipitation and its 5-unit bucket |
| `tavg`, `tavg_label` | Daily average temperature and its 5-unit bucket |
| `FrioExtremo` | Extreme-cold indicator (`tavg < -5`) |
| `IsUSHoliday` | US federal holiday indicator |
| `Prior_Block_Avg_Delay` | Avg delay at the origin airport in the *previous* departure time block (lag feature) |
| `Aircraft_Age` | Flight year minus aircraft manufacture year (FAA registry) |
````

- [ ] **Step 2: Update the Usage section.** In `README.md`, replace the fenced `## Usage` code block that currently shows `--dataset path/to/data.csv` with:

```bash
# Train a single algorithm (builds the medallion on first run)
python main.py --algorithm catboost --trials 20 --table-format csv

# Train all algorithms
python main.py --algorithm all --trials 10 --table-format csv

# Rebuild gold with a different study population
python main.py --algorithm all --rebuild --max-airports 100 --max-tail-numbers 800 \
    --table-format csv

# On an HPC node with more resources
python main.py --algorithm xgboost --spark-cores 16 --spark-memory 40g --table-format csv
```

- [ ] **Step 3: Update the Project Structure block** in `README.md` to add the new `data/` files. Replace the `data/` subtree lines with:

```
├── data/
│   ├── loader.py                    # Spark session
│   ├── tables.py                    # Medallion IO + build_or_load_gold orchestrator
│   ├── bronze.py                    # Raw -> bronze ingestion
│   ├── silver.py                    # Cleaning + weather/city join + labels
│   ├── gold.py                      # Silver -> model-ready gold
│   ├── enrichment.py                # Aircraft tail number join
│   ├── filtering.py                 # Top airports & tail numbers filter
│   ├── features.py                  # Time-block lag features & column definitions
│   └── splitting.py                 # Chronological train/val/test split
```

- [ ] **Step 4: Commit.**
```bash
git add README.md
git commit -m "docs: document medallion pipeline, raw schema, format, caps, RFE study"
```

---

### Task 12: Final verification

- [ ] **Step 1: Full suite.**
`wsl -d Ubuntu -e bash -lc 'bash ~/runtests.sh -v'`
Expected: ALL pass — prior 24 plus new: tables (~8), bronze (4), silver (4), features (+1), gold (1).

- [ ] **Step 2: Import the whole app.**
`wsl -d Ubuntu -e bash -lc 'cd /mnt/c/Users/Diego/Documents/TFG/Final_tfg_repo && ~/tfgvenv/bin/python -c "import main, data.tables, data.bronze, data.silver, data.gold; print(\"import ok\")"'`
Expected: `import ok`.

- [ ] **Step 3: Confirm no stale `--dataset`/`load_df` references remain.**
Use Grep for `args.dataset` and `load_df(` across `*.py` — expect no matches (except `data/loader.py`'s definition of `load_df`, which may remain unused; that is acceptable).

- [ ] **Step 4: Review the commit log.**
`git log --oneline -15`
Expected: the medallion commits on top of the prior branch work.

---

## Out of scope (manual follow-ups)

1. Running the full pipeline end-to-end on the real `datasets/Raw` data (needs the full dataset + minutes of Spark) and filling the README results table from the produced runs.
2. Regenerating `datasets/FlighData_Gold*` / `FlightData_Silver.csv` — the new medallion writes to `datasets/{bronze,silver,gold}/`; the legacy files can be removed once the new gold is validated.
3. Deleting `FeatureSelection.zip` / `ToTables.zip` from the repo root if desired (kept as archives).
