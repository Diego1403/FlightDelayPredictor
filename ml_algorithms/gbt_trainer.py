from pyspark.ml import PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from ml_algorithms._spark_helpers import (
    build_feature_pipeline, sample_param_grid, tune_threshold_and_save,
)


def train_gradient_boost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                         label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting Optimized GBT (Precision Focused: F0.3 Tuning) ===")

    prep_pipeline, idx_cols = build_feature_pipeline(categorical_cols, numerical_cols)
    prep_model = prep_pipeline.fit(train_df)

    train_cached = prep_model.transform(train_df).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()

    logger.info(f"Training rows: {train_cached.count()}")

    param_space = {
        "maxIter": [20, 50, 70],
        "maxDepth": [2, 5, 7],
        "stepSize": [0.05, 0.1],
        "subsamplingRate": [0.7, 0.8],
        "maxBins": [512]
    }
    candidates = sample_param_grid(param_space, n_trials)

    best_metric = 0.0
    best_params = candidates[0]
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial, params in enumerate(candidates, start=1):
        gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        model = gbt.fit(train_cached)
        metric_val = evaluator.evaluate(model.transform(val_cached))

        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logger.info(f"Trial {trial}: AUC-PR={metric_val:.4f} | Params={params}")

    logger.info(f"Best Params found: {best_params}")

    final_gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_gbt = final_gbt.fit(train_cached)

    val_preds = best_model_gbt.transform(val_cached)
    importances = best_model_gbt.featureImportances.toArray()
    best_thr = tune_threshold_and_save(
        val_preds, label_col, idx_cols, numerical_cols, importances, run_dir, logger
    )

    train_cached.unpersist()
    val_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_gbt]), test_df, best_thr
