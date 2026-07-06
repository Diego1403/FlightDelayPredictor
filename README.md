# Flight Delay Prediction with Machine Learning

[![CI](https://github.com/Diego1403/FlightDelayPredictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Diego1403/FlightDelayPredictor/actions/workflows/ci.yml)

Bachelor's Thesis  that predicts US domestic flight departure delays
(≥ 15 minutes) using PySpark and four machine learning models optimized for **precision**.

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
- **Population filters**  are applied to
  the full dataset before splitting; they define the study population rather than
  using label information.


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

The two `.zip` inputs are auto-extracted into `datasets/Raw/` on first run. Sources:
[BTS On-Time Performance](https://www.transtats.bts.gov/DL_SelectFields.aspx?gnoyr_VQ=FGJ),
the [FAA Releasable Aircraft Registry](https://www.faa.gov/licenses_certificates/aircraft_certification/aircraft_registry/releasable_aircraft_download),
and daily county weather from the [Ag Data weather dashboard](https://asmith-agdata.shinyapps.io/).

### Medallion layers

- **Bronze** — raw flights (2021–2025 unioned under a fixed schema), weather, the
  city-market lookup (with `City`/`State` parsed out), and US cities.
- **Silver** — cleaned flights (typed, cancelled flights removed, absent delay
  components zero-filled) joined with weather/city data, plus `ppt_label`,
  `tavg_label`, `FrioExtremo`, and `IsUSHoliday`.
- **Gold** — the model-ready table: silver + aircraft enrichment (from the FAA
  registry) + top-airport/tail filtering + `Prior_Block_Avg_Delay` + `Aircraft_Age`.
  This is what the models train on.

### Cleaning & join pipeline

The filters, transformations, and joins applied, in order:

| # | Type | What was done |
|---|------|---------------|
| 1 | transform | Union the yearly flight CSVs (2021–2025) under a fixed schema; parse `FlightDate` to a date |
| 2 | filter | Keep rows where `CRSDepTime` is not null |
| 3 | transform | Cast 21 numeric flight columns to int |
| 4 | transform | Zero-fill `CarrierDelay`, `WeatherDelay`, `NASDelay`, `SecurityDelay`, `LateAircraftDelay` when `DepDelayMinutes = 0` |
| 5 | filter | Remove cancelled flights (`Cancelled ≠ 1`) |
| 6 | transform | Drop arrival-side and cancellation columns (`ArrDelayMinutes`, `ArrDel15`, `ArrivalDelayGroups`, `CancellationCode`, `Cancelled`) |
| 7 | filter | Drop rows with nulls |
| 8 | join | Weather ⋈ uscities on `fips = county_fips` (inner) — maps county weather to cities |
| 9 | join | Weather ⋈ city-market lookup on city name (inner); lookup has `City`/`State` regex-extracted and rows with empty `State` removed |
| 10 | transform | Deduplicate weather to one row per (`Code`, date) |
| 11 | join | Flights ⋈ weather on `OriginCityMarketID = Code` and `FlightDate =` weather date (inner) |
| 12 | transform | Round `tavg`/`ppt` to int; convert `FlightDate` to `yyyyMMdd` int |
| 13 | filter | Drop rows with nulls |
| 14 | transform | Add `ppt_label` / `tavg_label` (5-unit buckets), `FrioExtremo` (`tavg < −5`), `IsUSHoliday` |
| 15 | join | Flights ⋈ FAA registry on `Tail_Number = 'N' + trim(N-NUMBER)` (left) — adds `YEAR MFR`, `MFR MDL CODE`, `ENG MFR MDL`, `TYPE ENGINE` |
| 16 | filter | Keep only the top 64 origin **and** destination airports by flight count |
| 17 | filter | Keep only the top 500 tail numbers by flight count |
| 18 | transform | Add `Prior_Block_Avg_Delay`: average delay per (day, origin airport, departure time block), lagged one block, joined back |
| 19 | filter | Select the model columns and drop rows with nulls (mostly failed FAA registry joins) |
| 20 | transform | Add `Aircraft_Age = Year − YEAR MFR`; cast aircraft code columns to string |

The result is the model-ready table that feeds the chronological train/validation/test split.

### Table format

`--table-format` chooses `parquet` (default) or `csv`. The project's runs use CSV
(`--table-format csv`, as in `run_batch.sbatch`).

### Study population (configurable)

Gold is filtered to a focused population: the **top `--max-airports`** origin/destination
airports (default 64) and **top `--max-tail-numbers`** tail numbers (default 500). These
caps are applied while building gold — changing them requires `--rebuild` because the
`Prior_Block_Avg_Delay` lag feature is computed on the filtered population.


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

## Project Structure

```
.
├── main.py                          # CLI entry point
├── util.py                          # Run folder setup, model save/load
├── requirements.txt
├── run_batch.sbatch                 # SLURM batch script (HPC cluster)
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
