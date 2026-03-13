import os
import pandas as pd
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from ml_algorithms.threshold import find_best_threshold_spark


def build_feature_pipeline(categorical_cols, numerical_cols):
    """Build a StringIndexer + VectorAssembler pipeline for Spark ML models."""
    stages = []
    idx_cols = []
    for c in categorical_cols:
        out_col = f"{c}_indexed"
        indexer = StringIndexer(inputCol=c, outputCol=out_col, handleInvalid="keep")
        stages.append(indexer)
        idx_cols.append(out_col)

    assembler = VectorAssembler(inputCols=idx_cols + numerical_cols, outputCol="features")
    stages.append(assembler)

    return Pipeline(stages=stages), idx_cols


def evaluate_spark_model(test_preds, label_col, idx_cols, numerical_cols,
                         importances, run_dir, logger, beta=0.3):
    """Threshold-tune, compute metrics, save artifacts. Returns best threshold."""
    best_thr, best_fbeta, preds_with_prob = find_best_threshold_spark(test_preds, label_col, beta=beta)
    logger.info(f"Optimization Complete. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    final_preds = preds_with_prob.withColumn(
        "prediction", F.when(F.col("prob_1") >= best_thr, 1.0).otherwise(0.0)
    )
    multi_evaluator = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction")

    accuracy = multi_evaluator.evaluate(final_preds, {multi_evaluator.metricName: "accuracy"})
    f1 = multi_evaluator.evaluate(final_preds, {multi_evaluator.metricName: "f1"})

    tp = final_preds.filter((F.col("prediction") == 1) & (F.col(label_col) == 1)).count()
    fp = final_preds.filter((F.col("prediction") == 1) & (F.col(label_col) == 0)).count()
    fn = final_preds.filter((F.col("prediction") == 0) & (F.col(label_col) == 1)).count()

    precision_class_1 = tp / (tp + fp + 1e-9)
    recall_class_1 = tp / (tp + fn + 1e-9)

    final_metrics = {
        "accuracy": accuracy,
        "f1": f1,
        "precision_class_1": precision_class_1,
        "recall_class_1": recall_class_1,
        "best_threshold": best_thr,
        "best_fbeta_score": best_fbeta
    }

    logger.info(f"Final Metrics: Precision (1)={precision_class_1:.4f}, Recall (1)={recall_class_1:.4f}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        feat_names = idx_cols + numerical_cols
        feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(
            os.path.join(run_dir, "feature_importances.csv"), index=False
        )
        pd.DataFrame([final_metrics]).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)

    return best_thr
