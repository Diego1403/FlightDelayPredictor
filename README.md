# Flight Delay Prediction with Machine Learning

[![CI](https://github.com/Diego1403/FlightDelayPredictor/actions/workflows/ci.yml/badge.svg)](https://github.com/Diego1403/FlightDelayPredictor/actions/workflows/ci.yml)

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
