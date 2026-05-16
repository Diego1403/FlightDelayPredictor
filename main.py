"""Flight Delay Prediction - ML Training Pipeline"""
import argparse
import logging

from data.loader import create_spark, load_df
from data.enrichment import enrich_with_aircraft_data
from data.filtering import filter_top_airports, filter_top_tail_numbers
from data.features import add_prior_block_features, get_model_dataframe, get_feature_columns
from data.splitting import temporal_split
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
    parser.add_argument("--dataset", default="datasets/FlightData_Silver.csv",
                        help="Path to the flight data CSV")
    parser.add_argument("--tail-numbers", default="datasets/Tailnumber_lookup.csv",
                        help="Path to the tail number lookup CSV")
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

    # Data pipeline
    df = load_df(spark, args.dataset)
    df = enrich_with_aircraft_data(df, spark, args.tail_numbers)
    df = filter_top_airports(df)
    df = filter_top_tail_numbers(df)
    df = add_prior_block_features(df)

    # Chronological split BEFORE model-frame prep: train on the past, test on the future
    train_df, val_df, test_df = temporal_split(df)
    train_df = get_model_dataframe(train_df).cache()
    val_df = get_model_dataframe(val_df).cache()
    test_df = get_model_dataframe(test_df).cache()
    logger.info(
        f"Split rows - train: {train_df.count()}, val: {val_df.count()}, test: {test_df.count()}"
    )

    # Feature definitions
    cat_cols, num_cols = get_feature_columns()
    label_col = "DepDel15"

    # Run selected algorithm(s)
    algos = ALGORITHMS if args.algorithm == "all" else {args.algorithm: ALGORITHMS[args.algorithm]}
    for name, runner in algos.items():
        logger.info(f"===== Running {name} =====")
        runner(cat_cols, num_cols, label_col, (train_df, val_df, test_df), n_trials=args.trials)

    spark.stop()


if __name__ == "__main__":
    main()
