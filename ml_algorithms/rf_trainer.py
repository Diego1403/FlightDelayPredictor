from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator

from ml_algorithms._spark_helpers import (
    build_feature_pipeline, sample_param_grid, tune_threshold_and_save,
)


def train_random_forest(train_df, val_df, test_df, categorical_cols, numerical_cols,
                        label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting Optimized Random Forest (Precision Focused: F0.3 Tuning) ===")

    prep_pipeline, idx_cols = build_feature_pipeline(categorical_cols, numerical_cols)
    prep_model = prep_pipeline.fit(train_df)

    train_cached = prep_model.transform(train_df).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()

    logger.info(f"Training rows: {train_cached.count()}")

    param_space = {
        "numTrees": [20, 50, 80],
        "maxDepth": [3, 5, 7, 10],
        "subsamplingRate": [0.7, 0.8, 0.9],
        "maxBins": [512, 1024],
        "featureSubsetStrategy": ["auto", "sqrt", "log2"]
    }
    candidates = sample_param_grid(param_space, n_trials)

    best_metric = 0.0
    best_params = candidates[0]
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial, params in enumerate(candidates, start=1):
        rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        model = rf.fit(train_cached)
        metric_val = evaluator.evaluate(model.transform(val_cached))

        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logger.info(f"Trial {trial}: AUC-PR={metric_val:.4f} | Params={params}")

    logger.info(f"Best Params found: {best_params}")

    final_rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_rf = final_rf.fit(train_cached)

    val_preds = best_model_rf.transform(val_cached)
    importances = best_model_rf.featureImportances.toArray()
    best_thr = tune_threshold_and_save(
        val_preds, label_col, idx_cols, numerical_cols, importances, run_dir, logger
    )

    train_cached.unpersist()
    val_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_rf]), test_df, best_thr
