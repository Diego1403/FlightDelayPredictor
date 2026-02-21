import os
import numpy as np
import pandas as pd
import logging
import random
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.classification import GBTClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

def train_gradient_boost(df, categorical_cols, numerical_cols, label_col, logging, run_dir=None, n_trials=20):
    logging.info("=== Starting Optimized GBT (Precision Focused: F0.5 Tuning) ===")

    # Split the data
    train_raw, val_df, test_df = df.randomSplit([0.6, 0.2, 0.2], seed=42)

    train_balanced = train_raw
    # Feature engineering pipeline
    stages = []
    idx_cols = []
    for c in categorical_cols:
        out_col = f"{c}_indexed"
        indexer = StringIndexer(inputCol=c, outputCol=out_col, handleInvalid="keep")
        stages.append(indexer)
        idx_cols.append(out_col)

    assembler = VectorAssembler(inputCols=idx_cols + numerical_cols, outputCol="features")
    stages.append(assembler)

    prep_pipeline = Pipeline(stages=stages)
    prep_model = prep_pipeline.fit(train_balanced)

    # Transform and cache
    train_cached = prep_model.transform(train_balanced).select("features", label_col).cache()
    val_cached = prep_model.transform(val_df).select("features", label_col).cache()
    test_cached = prep_model.transform(test_df).select("features", label_col).cache()
    
    logging.info(f"Training rows: {train_cached.count()}")

    # Tune hyperparameters randomly
    param_space = {
        "maxIter": [20,50,70],
        "maxDepth": [2, 5,7],
        "stepSize": [0.05, 0.1],
        "subsamplingRate": [0.7, 0.8],
        "maxBins": [512]
    }

    best_metric = 0.0
    best_params = {}
    evaluator = BinaryClassificationEvaluator(labelCol=label_col, metricName="areaUnderPR")

    for trial in range(n_trials):
        params = {k: random.choice(v) for k, v in param_space.items()}
        gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **params)
        
        model = gbt.fit(train_cached)
        preds = model.transform(val_cached)
        
        metric_val = evaluator.evaluate(preds)
        
        if metric_val > best_metric:
            best_metric = metric_val
            best_params = params
        logging.info(f"Trial {trial+1}: AUC-PR={metric_val:.4f}")

    # Train final model
    final_gbt = GBTClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_gbt = final_gbt.fit(train_cached)
    test_preds = best_model_gbt.transform(test_cached)

    # Tune decision threshold
    # Extract class probability
    preds_with_prob = test_preds.withColumn("prob_1", vector_to_array(F.col("probability"))[1])

    # Aggregate on Spark

    # Create probability bins
    preds_binned = preds_with_prob.withColumn("prob_bin", F.round(F.col("prob_1"), 3))
    
    # Aggregate bin counts
    bin_stats = preds_binned.groupBy("prob_bin", label_col).count().collect()
    
    # Driver side calculation

    # Map bin counts
    from collections import defaultdict
    data_map = defaultdict(lambda: {0: 0, 1: 0})
    
    total_positives = 0
    for row in bin_stats:
        p = row['prob_bin']
        l = row[label_col]
        c = row['count']
        data_map[p][l] = c
        if l == 1:
            total_positives += c

    # Sort bins descending
    sorted_bins = sorted(data_map.keys(), reverse=True)
    
    best_thr = 0.5
    best_fbeta = 0.0
    
    # Precision priority beta
    beta = 0.3 
    
    current_tp = 0
    current_fp = 0
    
    # Iterate threshold bins
    for p_bin in sorted_bins:
        # Accumulate positive predictions
        current_tp += data_map[p_bin][1]
        current_fp += data_map[p_bin][0]
        
        # Calculate false negatives
        current_fn = total_positives - current_tp
        
        # Avoid zero division
        if (current_tp + current_fp) == 0: continue
        
        prec = current_tp / (current_tp + current_fp)
        rec = current_tp / (current_tp + current_fn + 1e-9)
        
        # Compute F-Beta score
        numerator = (1 + beta**2) * (prec * rec)
        denominator = (beta**2 * prec) + rec + 1e-9
        f_beta = numerator / denominator
        
        # Update best threshold
        if f_beta > best_fbeta:
            best_fbeta = f_beta
            best_thr = p_bin

    logging.info(f"Optimization Complete. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    # Final model evaluation

    # Apply optimized threshold
    final_preds = preds_with_prob.withColumn("prediction", F.when(F.col("prob_1") >= best_thr, 1.0).otherwise(0.0))

    multi_evaluator = MulticlassClassificationEvaluator(labelCol=label_col, predictionCol="prediction")

    # Compute evaluation metrics
    accuracy = multi_evaluator.evaluate(final_preds, {multi_evaluator.metricName: "accuracy"})
    f1 = multi_evaluator.evaluate(final_preds, {multi_evaluator.metricName: "f1"})
    
    # Manual precision recall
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

    logging.info(f"Final Metrics: Precision (1)={precision_class_1:.4f}, Recall (1)={recall_class_1:.4f}")

    # Save run artifacts
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        # Save feature importances
        importances = best_model_gbt.featureImportances.toArray()
        feat_names = idx_cols + numerical_cols
        feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(os.path.join(run_dir, "feature_importances.csv"), index=False)
        pd.DataFrame([final_metrics]).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)

    # Free cached data
    train_cached.unpersist()
    val_cached.unpersist()
    test_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_gbt]), test_df, best_thr
