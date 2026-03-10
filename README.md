# Flight Delay Prediction with Machine Learning

Bachelor's Thesis (TFG) project that predicts flight departure delays using PySpark and multiple ML algorithms.

## Overview

This pipeline trains and evaluates four classification models on US domestic flight data enriched with weather and aircraft metadata. The goal is to predict whether a flight will be delayed by 15+ minutes (`DepDel15`), optimizing for precision via F-beta threshold tuning.

### Algorithms

- **CatBoost** - Gradient boosting with native categorical support (Optuna tuning)
- **XGBoost** - Gradient boosting with label-encoded categoricals (Optuna tuning)
- **Gradient Boosted Trees (GBT)** - PySpark ML implementation (random search)
- **Random Forest** - PySpark ML implementation (random search)

## Project Structure

```
.
├── main.py                          # CLI entry point
├── util.py                          # Run folder setup, model save/load
├── requirements.txt
├── run_batch.sbatch                 # SLURM batch script
├── data/
│   ├── loader.py                    # Spark session & CSV loading
│   ├── enrichment.py                # Aircraft tail number join
│   ├── filtering.py                 # Top airports & tail numbers filter
│   └── features.py                  # Time-block lag features & column definitions
├── runners/
│   └── runners.py                   # Orchestrates train + evaluate + save per algorithm
└── ml_algorithms/
    ├── catboost_trainer.py
    ├── xgboost_trainer.py
    ├── gbt_trainer.py
    ├── rf_trainer.py
    ├── threshold.py                 # Shared F-beta threshold tuning
    └── evaluation/
        └── evaluate.py              # Metrics, plots, MLflow logging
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

# Custom dataset path
python main.py --algorithm xgboost --dataset path/to/data.csv --tail-numbers path/to/lookup.csv
```

## Data

Place the following files in `datasets/` (gitignored):

- `FlightData_Silver.csv` - Main flight dataset with weather features
- `Tailnumber_lookup.csv` - FAA aircraft registry for tail number enrichment

## Results

Each training run creates a timestamped folder under `runs/` containing:

- `metrics.csv` - Classification metrics
- `feature_importances.csv` - Feature ranking
- `evaluation.png` - 6-panel evaluation plot (confusion matrix, ROC, PR curve, probability distribution, calibration, KS statistic)
- `model/` - Serialized model (Spark or joblib)
- Training log file
