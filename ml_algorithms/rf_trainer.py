import random
from pyspark.ml import PipelineModel
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from ml_algorithms._spark_helpers import build_feature_pipeline, evaluate_spark_model


def train_random_forest(df, categorical_cols, numerical_cols, label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting Optimized Random Forest (Precision Focused: F0.5 Tuning) ===")

    train_raw, val_df, test_df = df.randomSplit([0.6, 0.2, 0.2], seed=42)

    prep_pipeline, idx_cols = build_feature_pipeline(categorical_cols, numerical_cols)
    prep_model = prep_pipeline.fit(train_raw)

    train_cached = prep_model.transform(train_raw).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()
    test_cached = prep_model.transform(test_df).select("features", label_col).cache()

    logger.info(f"Training rows: {train_cached.count()}")

    param_space = {
        "numTrees": [20, 50, 80],
        "maxDepth": [3, 5, 7, 10],
        "subsamplingRate": [0.7, 0.8, 0.9],
        "maxBins": [512, 1024],
        "featureSubsetStrategy": ["auto", "sqrt", "log2"]
    }

    best_metric = 0.0
    best_params = {}
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial in range(n_trials):
        params = {k: random.choice(v) for k, v in param_space.items()}
        rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        model = rf.fit(train_cached)

        preds = model.transform(val_cached)
        metric_val = evaluator.evaluate(preds)

        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logger.info(f"Trial {trial+1}: AUC-PR={metric_val:.4f} | Params={params}")

    logger.info(f"Best Params found: {best_params}")

    final_rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_rf = final_rf.fit(train_cached)
    test_preds = best_model_rf.transform(test_cached)

    importances = best_model_rf.featureImportances.toArray()
    best_thr = evaluate_spark_model(
        test_preds, label_col, idx_cols, numerical_cols,
        importances, run_dir, logger
    )

    train_cached.unpersist()
    val_cached.unpersist()
    test_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_rf]), test_df, best_thr
