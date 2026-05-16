import logging

from ml_algorithms.xgboost_trainer import train_xgboost
from ml_algorithms.catboost_trainer import train_catboost
from ml_algorithms.gbt_trainer import train_gradient_boost
from ml_algorithms.rf_trainer import train_random_forest
from ml_algorithms.evaluation.evaluate import test_model, test_model_pandas
from util import setup_run_folder, save_model

module_logger = logging.getLogger(__name__)


def _eval_pandas(test_df, categorical_cols, numerical_cols, label_col, model, run_dir, threshold):
    # Pandas trainers already scored the test set once with the frozen threshold;
    # test_df carries the probability/prediction columns, so no model re-inference.
    test_model_pandas(test_df=test_df, label_col=label_col, run_dir=run_dir)


def _eval_spark(test_df, categorical_cols, numerical_cols, label_col, model, run_dir, threshold):
    test_model(
        test_df=test_df, label_col=label_col,
        pipeline_model=model, run_dir=run_dir, threshold=threshold
    )


def _run_algorithm(model_name, train_fn, eval_fn, categorical_cols, numerical_cols,
                   label_col, splits, n_trials):
    run_dir, logger = setup_run_folder(model_name)
    train_df, val_df, test_df = splits

    logger.info(f"Training {model_name} model...")
    model, eval_test_df, best_thr = train_fn(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col,
        logger, run_dir=run_dir, n_trials=n_trials
    )

    logger.info("Evaluating model on the held-out test set...")
    eval_fn(eval_test_df, categorical_cols, numerical_cols, label_col, model, run_dir, best_thr)

    save_model(run_dir, model)
    del model
    logger.info(f"Stored in: {run_dir}")


def run_xgboost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("XGBoost", train_xgboost, _eval_pandas,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)


def run_catboost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("CatBoost", train_catboost, _eval_pandas,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)


def run_gradient_boost(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("GradientBoost", train_gradient_boost, _eval_spark,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)


def run_random_forest(categorical_cols, numerical_cols, label_col, splits, n_trials=20):
    _run_algorithm("RandomForest", train_random_forest, _eval_spark,
                   categorical_cols, numerical_cols, label_col, splits, n_trials)
