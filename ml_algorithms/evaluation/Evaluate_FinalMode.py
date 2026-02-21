import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.ml.functions import vector_to_array
# Evaluation metric imports
from sklearn.metrics import (roc_curve, auc, precision_recall_curve, 
                             confusion_matrix, accuracy_score, 
                             precision_score, recall_score)

def evaluate_and_plot(model_path, df_test, label_col="DepDel15"):
    """Evaluate and plot model."""
    print(f"--- Loading model from {model_path} ---")
    try:
        model = PipelineModel.load(model_path)
    except Exception as e:
        print(f"Could not load as PipelineModel, trying generic load... Error: {e}")
        from pyspark.ml.classification import GBTClassificationModel
        model = GBTClassificationModel.load(model_path)

    print("--- Transforming Test Data ---")
    predictions = model.transform(df_test)
    
    # Extract positive probability
    preds_subset = predictions.select(
        F.col(label_col).alias("label"),
        vector_to_array("probability")[1].alias("score"),
        "prediction"
    )

    print("--- Collecting predictions to Driver (Pandas) ---")
    y_true_pred_pdf = preds_subset.toPandas()

    y_true = y_true_pred_pdf["label"]
    y_scores = y_true_pred_pdf["score"]
    y_pred = y_true_pred_pdf["prediction"]

    # Generate evaluation plots
    plt.style.use('seaborn-v0_8-whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    # Plot ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    
    axes[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    axes[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0].set_title('ROC Curve')
    axes[0].set_xlabel('False Positive Rate')
    axes[0].set_ylabel('True Positive Rate')
    axes[0].legend(loc="lower right")

    # Plot precision recall
    precision_curve, recall_curve, _ = precision_recall_curve(y_true, y_scores)
    pr_auc = auc(recall_curve, precision_curve)
    
    axes[1].plot(recall_curve, precision_curve, color='green', lw=2, label=f'PR-AUC = {pr_auc:.2f}')
    axes[1].set_title('Precision-Recall Curve')
    axes[1].set_xlabel('Recall')
    axes[1].set_ylabel('Precision')
    axes[1].legend(loc="lower left")

    # Plot confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[2], 
                xticklabels=['Not Delayed', 'Delayed'], 
                yticklabels=['Not Delayed', 'Delayed'])
    axes[2].set_title('Confusion Matrix')
    axes[2].set_xlabel('Predicted Label')
    axes[2].set_ylabel('True Label')

    plt.tight_layout()
    plt.show()

    # Compute scalar metrics
    prec_scalar = precision_score(y_true, y_pred)
    rec_scalar = recall_score(y_true, y_pred)
    acc_scalar = accuracy_score(y_true, y_pred)

    print("\n" + "="*30)
    print("   MODEL EVALUATION REPORT   ")
    print("="*30)
    print(f"ROC-AUC Score:   {roc_auc:.4f}")
    print(f"PR-AUC Score:    {pr_auc:.4f}")
    print("-" * 30)
    print(f"Precision:       {prec_scalar:.4f}")
    print(f"Recall:          {rec_scalar:.4f}")
    print(f"Accuracy:        {acc_scalar:.4f}")
    print("="*30 + "\n")