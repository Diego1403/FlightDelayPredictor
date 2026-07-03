# Medallion Data Pipeline — Design

**Status:** Approved (2026-05-26)

## Goal

Port the original Databricks pipeline (from `ToTables.zip`) into the repository as a
local, file-based **bronze → silver → gold** medallion pipeline that:

- reads the original raw datasets directly from `datasets/Raw/`,
- persists all three layers (bronze, silver, gold) to disk,
- lets `main.py` skip straight to the gold table when it already exists ("start from
  bronze only if no gold table exists"),
- writes tables in CSV or Parquet (parameter default Parquet; the project's actual
  runs use CSV).

The **gold** table is the fully feature-engineered, model-ready table — the same
27-column shape as the existing `datasets/FlighData_Gold_csv` — which the temporal
split and the four trainers already consume.

## Background: what the source archives contain

**`ToTables.zip`** — the original ingestion/cleaning/join pipeline (Databricks
notebooks using Delta tables + Unity Catalog names `tfg.default.*`). These are the
transforms to port:

- `LoadBronze_FlightData` — read `2021.csv`…`2025.csv` with an explicit schema, union
  them, convert `FlightDate` to a date.
- `LoadBronze_WeatherData` — read `weater_data.csv` (note original filename typo) with
  an explicit schema.
- `LoadLUTCityMarket` — read `LookUpTable/L_CITY_MARKET_ID.csv`, extract `City`/`State`
  from `Description` via regex, drop empty-state rows.
- `BronzeToSilver_FlightData` — the **flight cleaning**: cast a set of columns to int,
  set null delay components to 0 when `DepDelayMinutes == 0`, drop cancelled flights,
  drop arrival columns + `CancellationCode` + `Cancelled`, `na.drop`.
- `Silver_JoinWeatherAndFlight` — the **weather/city enrichment**: join weather with
  `uscities` (on `fips == county_fips`) and the city-market LUT, convert `date` to a
  date and `FlightDate` to an int `yyyyMMdd`, join weather onto flights on
  `(OriginCityMarketID == Code)` and matching date, round `tavg`/`ppt` to ints, derive
  `ppt_label`/`tavg_label` (interval size 5), `FrioExtremo` (`tavg < -5`), and
  `IsUSHoliday` (via the `holidays` package).
- `SilverToGold_JoinedWeatherAndFlight` — the original gold was a thin RFE subset; it
  is **superseded** here (see below).

**`FeatureSelection.zip`** — `FlightRFE`, an exploratory feature-selection *study*
(sample 10% of silver, build StringIndexer→OneHotEncoder→VectorAssembler→
`UnivariateFeatureSelector`, then a RandomForest importance ranking). It is **not a
data transform** and is **not ported**. Its conclusions — which features were selected
and why — are summarized in the README only.

## Decisions (locked)

1. **Gold = rich model-ready table.** `main.py` enters at gold; the aircraft
   enrichment, top-airport/tail filtering, and prior-block/aircraft-age features that
   currently live in `enrichment.py`/`filtering.py`/`features.py` become the
   **silver → gold** step. The thin RFE gold from the zip is not used.
2. **Storage layout:** `datasets/{bronze,silver,gold}/<table>/` (new clean medallion
   folders).
3. **`IsUSHoliday`:** add the `holidays` PyPI package and compute it via a UDF, as the
   original did.
4. **Output format:** a `--table-format {parquet,csv}` flag whose default is
   `parquet`; the SLURM script and README examples pass `csv`, so the project's runs
   produce CSV.
5. **FeatureSelection / RFE:** not ported to code; summarized in README.
6. **Filtering placement:** the top-airport / top-tail filters stay a **build-time**
   step inside silver → gold, because `Prior_Block_Avg_Delay` is computed on the
   filtered population. They are exposed as `--max-airports` (default 64) and
   `--max-tail-numbers` (default 500); changing them requires `--rebuild`.

## Architecture

New modules under `data/`:

| File | Responsibility |
|------|----------------|
| `data/tables.py` | `read_table(spark, path, fmt)`, `write_table(df, path, fmt)`, `table_exists(path, fmt)`, medallion path helpers, `build_or_load_gold(spark, cfg)` orchestrator, and auto-extraction of the two raw zips when their CSVs are absent |
| `data/bronze.py` | `load_bronze_flight`, `load_bronze_weather`, `load_bronze_city_market_lut`, `load_bronze_uscities` — all reading from `datasets/Raw/` |
| `data/silver.py` | `bronze_to_silver_flight` (cleaning) and `silver_join_weather` (weather/city enrichment) |
| `data/gold.py` | `silver_to_gold` — calls existing `enrich_with_aircraft_data`, `filter_top_airports`, `filter_top_tail_numbers`, `add_prior_block_features`, `get_model_dataframe` |

Existing `data/enrichment.py`, `data/filtering.py`, `data/features.py`,
`data/splitting.py`, `data/loader.py` are unchanged in behavior; `gold.py` composes
them. `filtering.py`'s `n` parameters are surfaced through `silver_to_gold` so the CLI
caps flow through.

## Data flow

```
datasets/Raw/
  2021.csv … 2025.csv           weater_data.csv
  LookUpTable/L_CITY_MARKET_ID.csv (from LookUpTable.zip, auto-extracted)
  uscities.csv (from simplemaps_uscities_basicv1.90.zip, auto-extracted)
        │
        ▼  bronze.py
datasets/bronze/{flight, weather, city_market_lut, uscities}
        │
        ▼  silver.py  (bronze_to_silver_flight → silver_join_weather)
datasets/silver/flight_weather        (== today's FlightData_Silver)
        │
        ▼  gold.py    (enrich aircraft → filter top airports/tails →
        │              prior-block features → model column select)
datasets/gold/model_ready             (== today's FlighData_Gold, the FINAL dataset)
        │
        ▼  main.py: temporal_split → train four models
```

`build_or_load_gold(spark, cfg)`:

```
if table_exists(gold_path, fmt) and not cfg.rebuild:
    return read_table(spark, gold_path, fmt)          # fast path
# else build the chain, persisting each layer:
bronze_* = load_bronze_*(...);            write_table each
silver   = silver_join_weather(bronze_to_silver_flight(bronze_flight), ...)
           write_table(silver)
gold     = silver_to_gold(silver, tail_numbers_path, max_airports, max_tail_numbers)
           write_table(gold)
return gold
```

Intermediate layers are also skipped individually if their table already exists and
`--rebuild` was not passed (so a run that already has silver but no gold rebuilds only
gold). "Start from bronze only if no gold exists" holds: a missing gold triggers the
chain; a present gold short-circuits it.

## The final (gold) dataset schema

One row per flight. Label `DepDel15` (1 if departure delayed ≥ 15 min). Features:

- **Temporal:** `Month`, `Quarter`, `DayofMonth`, `DayOfWeek`, `DepTimeBlk`, `ArrTimeBlk`
- **Route/carrier:** `OriginAirportID`, `DestAirportID`, `DOT_ID_Operating_Airline`,
  `City`, `Distance`, `DistanceGroup`, `Tail_Number`
- **Weather:** `tavg`, `ppt`, `tavg_label`, `ppt_label`, `FrioExtremo`, `IsUSHoliday`
- **Aircraft:** `TYPE ENGINE`, `ENG_MFR_MDL`, `MFR_MDL_CODE`, `Aircraft_Age`
- **Engineered:** `Prior_Block_Avg_Delay` (avg delay at origin in the previous
  departure time block; backward-looking, no leakage)

## Required raw inputs (documented in README)

- **Flights** `datasets/Raw/{2021..2025}.csv` — BTS On-Time columns incl. `Year`,
  `Quarter`, `Month`, `DayofMonth`, `DayOfWeek`, `FlightDate`,
  `DOT_ID_Reporting_Airline`, `Tail_Number`, `Flight_Number_Reporting_Airline`,
  `OriginAirportID`, `OriginCityMarketID`, `DestAirportID`, `DestCityMarketID`,
  `CRSDepTime`, `DepDelayMinutes`, `DepDel15`, `DepTimeBlk`, `CRSArrTime`, `ArrTimeBlk`,
  `Cancelled`, `CancellationCode`, `Distance`, `DistanceGroup`, and the delay-component
  columns (`CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`,
  `LateAircraftDelay`). (Bronze renames `Reporting`→`Operating`.)
- **Weather** `datasets/Raw/weater_data.csv` — `st_abb`, `st_code`, `county_name`,
  `fips`, `date` (int `yyyyMMdd`), `stability`, `tavg`, `ppt`.
- **City-market LUT** `datasets/Raw/LookUpTable/L_CITY_MARKET_ID.csv` — `Code`,
  `Description`.
- **US cities** `datasets/Raw/uscities.csv` — provides `city`, `county_fips`.
- **Aircraft registry** `datasets/Raw/Tailnumber_lookup.csv` — FAA registry
  (`N-NUMBER`, `YEAR MFR`, `MFR MDL CODE`, `ENG MFR MDL`, `TYPE ENGINE`).

`LookUpTable.zip` and `simplemaps_uscities_basicv1.90.zip` are auto-extracted into
`datasets/Raw/` if their CSVs are missing.

## CLI (main.py additions)

- `--raw-dir` (default `datasets/Raw`)
- `--tables-dir` (default `datasets`)
- `--table-format {parquet,csv}` (default `parquet`)
- `--rebuild` (force full rebuild, ignoring existing tables)
- `--max-airports` (default 64)
- `--max-tail-numbers` (default 500)

The existing `--dataset` / `--tail-numbers` flags are reworked: `--tail-numbers`
remains (default `datasets/Raw/Tailnumber_lookup.csv`); `--dataset` is removed in favor
of the medallion tables. `run_batch.sbatch` and README examples pass `--table-format csv`.

## Dependencies

Add `holidays` to `requirements.txt` (bounded, e.g. `holidays>=0.40`).

## Testing (run in WSL; PySpark workers can't run on native Windows)

Unit tests with small synthetic Spark DataFrames:

- `bronze_to_silver_flight`: cancelled dropped, null delay→0 when `DepDelayMinutes==0`,
  arrival/cancellation columns dropped, int casts.
- `silver_join_weather`: weather↔uscities (`fips==county_fips`) and city-market join
  keys; `ppt_label`/`tavg_label` bucketing (interval 5); `FrioExtremo` boundary
  (`tavg < -5`); `IsUSHoliday` for a known holiday vs non-holiday date.
- `silver_to_gold`: produces the expected model-ready columns and applies the caps.
- `tables.py`: `write_table`→`read_table` round-trip for both csv and parquet;
  `table_exists` true/false; `build_or_load_gold` reads gold and does **not** invoke
  bronze when a gold table is present (shortcut), and builds when it is absent.

## README additions

Required raw schemas (above), the medallion layers + gold-shortcut behavior, the
`--table-format` flag (csv vs parquet), the configurable `--max-airports` /
`--max-tail-numbers` caps (and that changing them needs `--rebuild`), and a short
summary of the RFE feature-selection study's conclusions.

## Out of scope

- Running the RFE study at pipeline time (archived study only).
- Delta/Unity-Catalog features from the original notebooks (local files instead).
- Re-tuning models or regenerating the results table (separate manual step).
