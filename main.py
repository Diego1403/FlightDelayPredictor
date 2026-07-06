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
    parser.add_argument("--sample-fraction", type=float, default=None,
                        help="Randomly sample this fraction of the gold table before "
                             "splitting (smoke tests only, e.g. 0.001)")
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
    gold_df = build_or_load_gold(spark, cfg)
    if args.sample_fraction:
        logger.warning(f"Sampling {args.sample_fraction} of gold rows (smoke test).")
        gold_df = gold_df.sample(fraction=args.sample_fraction, seed=42)
    gold_df = gold_df.cache()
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
