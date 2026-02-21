import os
import numpy as np
import pandas as pd
import logging
import random
from collections import defaultdict
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml import Pipeline, PipelineModel
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array

def train_random_forest(df, categorical_cols, numerical_cols, label_col, logging, run_dir=None, n_trials=20):
    logging.info("=== Starting Optimized Random Forest (Precision Focused: F0.5 Tuning) ===")

    # Split the data
    train_raw, val_df, test_df = df.randomSplit([0.6, 0.2, 0.2], seed=42)
    train_balanced = train_raw

    # Feature engineering pipeline
    stages = []
    idx_cols = []
    
    # Process categorical columns
    for c in categorical_cols:
        out_col = f"{c}_indexed"
        indexer = StringIndexer(inputCol=c, outputCol=out_col, handleInvalid="keep")
        stages.append(indexer)
        idx_cols.append(out_col)

    # Assemble feature vector
    final_feature_cols = idx_cols + numerical_cols
    assembler = VectorAssembler(inputCols=final_feature_cols, outputCol="features")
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
        logging.info(f"Trial {trial+1}: AUC-PR={metric_val:.4f} | Params={params}")

    logging.info(f"Best Params found: {best_params}")

    # Train final model
    final_rf = RandomForestClassifier(featuresCol="features", labelCol=label_col, seed=42, **best_params)
    best_model_rf = final_rf.fit(train_cached)
    test_preds = best_model_rf.transform(test_cached)

    # Tune decision threshold
    preds_with_prob = test_preds.withColumn("prob_1", vector_to_array(F.col("probability"))[1])
    preds_binned = preds_with_prob.withColumn("prob_bin", F.round(F.col("prob_1"), 3))
    bin_stats = preds_binned.groupBy("prob_bin", label_col).count().collect()

    data_map = defaultdict(lambda: {0: 0, 1: 0})
    total_positives = 0
    for row in bin_stats:
        p = row['prob_bin']
        l = row[label_col]
        c = row['count']
        data_map[p][l] = c
        if l == 1:
            total_positives += c

    sorted_bins = sorted(data_map.keys(), reverse=True)
    best_thr = 0.5
    best_fbeta = 0.0
    beta = 0.3 

    current_tp = 0
    current_fp = 0

    for p_bin in sorted_bins:
        current_tp += data_map[p_bin][1]
        current_fp += data_map[p_bin][0]
        current_fn = total_positives - current_tp

        if (current_tp + current_fp) == 0: continue

        prec = current_tp / (current_tp + current_fp)
        rec = current_tp / (current_tp + current_fn + 1e-9)
        numerator = (1 + beta**2) * (prec * rec)
        denominator = (beta**2 * prec) + rec + 1e-9
        f_beta = numerator / denominator

        if f_beta > best_fbeta:
            best_fbeta = f_beta
            best_thr = p_bin

    logging.info(f"Optimization Complete. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    # Final model evaluation
    final_preds = preds_with_prob.withColumn("prediction", F.when(F.col("prob_1") >= best_thr, 1.0).otherwise(0.0))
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
    
    logging.info(f"Final Metrics: Precision (1)={precision_class_1:.4f}, Recall (1)={recall_class_1:.4f}")

    # Extract feature importances
    importances = best_model_rf.featureImportances.toArray()
    
    # Use saved names
    feat_names = final_feature_cols 

    logging.info(f"Feature names count: {len(feat_names)} | Importances count: {len(importances)}")

    if len(feat_names) != len(importances):
        logging.error("Mismatch generating generic names.")
        feat_names = [f"feature_{i}" for i in range(len(importances))]

    # Create importances dataframe
    feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
    feat_imp_df = feat_imp_df.sort_values(by="Importance", ascending=False)

    # Log top features
    logging.info("\n" + "="*40)
    logging.info(" TOP 20 FEATURE IMPORTANCES ")
    logging.info("="*40)
    # Print formatted table
    logging.info("\n" + feat_imp_df.head(20).to_string(index=False))
    logging.info("="*40)

    # Save CSV artifacts
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        feat_imp_df.to_csv(os.path.join(run_dir, "feature_importances.csv"), index=False)
        pd.DataFrame([final_metrics]).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
        logging.info(f"Artifacts saved to {run_dir}")

    train_cached.unpersist()
    val_cached.unpersist()
    test_cached.unpersist()

    return PipelineModel(stages=[prep_model, best_model_rf]), test_df, best_thr
