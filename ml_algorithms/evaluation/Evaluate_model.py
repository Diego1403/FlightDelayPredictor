import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import mlflow
from scipy.stats import ks_2samp
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve, 
    classification_report, accuracy_score, precision_score, 
    recall_score, f1_score, roc_auc_score, average_precision_score,
    log_loss, balanced_accuracy_score, cohen_kappa_score, matthews_corrcoef
)
from sklearn.calibration import calibration_curve
from pyspark.ml.evaluation import BinaryClassificationEvaluator, MulticlassClassificationEvaluator
from pyspark.sql.functions import col, udf, lit
from pyspark.sql.types import FloatType

# Configure plot style
sns.set(style="whitegrid", font_scale=1.0)
PALETTE = sns.color_palette("muted")

def _calculate_and_log_artifacts(y_true, y_pred, y_prob, label_col, run_dir):
    """Calculate metrics and plots."""
    
    # Compute extended metrics
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    metrics = {
        # Basic classification metrics
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "auc_roc": roc_auc_score(y_true, y_prob),
        "auc_pr": average_precision_score(y_true, y_prob),
        
        # Advanced additional metrics
        "specificity": specificity,
        "log_loss": log_loss(y_true, y_prob),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "kappa": cohen_kappa_score(y_true, y_pred),
        "mcc": matthews_corrcoef(y_true, y_pred)
    }

    print(f"\n===== EXTENDED MODEL METRICS =====")
    print(f"{'Metric':<20} | {'Value':<10}")
    print("-" * 33)
    for k, v in metrics.items():
        print(f"{k:<20} | {v:.4f}")

    # Save metrics CSV
    metrics_path = os.path.join(run_dir, "metrics.csv")
    pd.DataFrame(list(metrics.items()), columns=["Metric", "Value"]).to_csv(metrics_path, index=False)

    # Generate evaluation plots
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Model Evaluation: {label_col}", fontsize=16)
    
    # Plot confusion matrix
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues", ax=axes[0, 0])
    axes[0, 0].set_title(f"Confusion Matrix (MCC={metrics['mcc']:.3f})")
    axes[0, 0].set_xlabel("Predicted")
    axes[0, 0].set_ylabel("Actual")

    # Plot ROC curve
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    axes[0, 1].plot(fpr, tpr, lw=2, color=PALETTE[1], label=f"AUC = {metrics['auc_roc']:.3f}")
    axes[0, 1].plot([0, 1], [0, 1], 'k--', lw=1)
    axes[0, 1].set_title("ROC Curve")
    axes[0, 1].legend(loc="lower right")

    # Plot precision recall
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    axes[0, 2].plot(rec, prec, lw=2, color=PALETTE[2], label=f"AUC = {metrics['auc_pr']:.3f}")
    axes[0, 2].set_title("Precision-Recall Curve")
    axes[0, 2].set_xlabel("Recall")
    axes[0, 2].set_ylabel("Precision")
    axes[0, 2].legend(loc="lower left")

    # Plot probability distribution
    sns.histplot(x=y_prob, hue=y_true, kde=True, element="step", stat="density", common_norm=False, ax=axes[1, 0], palette="Set1")
    axes[1, 0].set_title("Prediction Probability Distribution")
    axes[1, 0].set_xlabel("Probability of Positive Class")
    
    # Plot calibration curve
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=10)
    axes[1, 1].plot(prob_pred, prob_true, marker='o', lw=2, label="Model")
    axes[1, 1].plot([0, 1], [0, 1], 'k--', label="Perfectly Calibrated")
    axes[1, 1].set_title("Calibration Curve")
    axes[1, 1].set_xlabel("Mean Predicted Probability")
    axes[1, 1].set_ylabel("Fraction of Positives")
    axes[1, 1].legend()

    # Plot KS statistic
    pos_probs = y_prob[y_true == 1]
    neg_probs = y_prob[y_true == 0]
    # Compute KS statistic
    ks_stat, p_value = ks_2samp(pos_probs, neg_probs)
    # Draw CDF curves
    sns.ecdfplot(data=pos_probs, ax=axes[1, 2], label="Positive (1)", color="blue")
    sns.ecdfplot(data=neg_probs, ax=axes[1, 2], label="Negative (0)", color="red")
    axes[1, 2].set_title(f"KS Statistic Plot (KS={ks_stat:.3f})")
    axes[1, 2].legend()

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plot_path = os.path.join(run_dir, "evaluation.png")
    plt.savefig(plot_path)
    plt.close()
    
    print(f"📁 Results saved to: {run_dir}")

    # Log to MLflow
    active_run = mlflow.active_run()
    if active_run:
        print(f"Logging to active MLflow run: {active_run.info.run_id}")
        _log_to_mlflow(metrics, metrics_path, plot_path)
    else:
        try:
            with mlflow.start_run():
                _log_to_mlflow(metrics, metrics_path, plot_path)
        except Exception as e:
            print(f"⚠️ Could not log to MLflow: {e}")

    # Print classification report
    print("\nClassification Report:\n")
    print(classification_report(y_true, y_pred))

def _log_to_mlflow(metrics, metrics_path, plot_path):
    for k, v in metrics.items():
        mlflow.log_metric(k, v)
    mlflow.log_artifact(metrics_path)
    mlflow.log_artifact(plot_path)
    print("📈 Metrics logged to MLflow.")

# Public evaluation functions

def test_model(test_df, label_col, pipeline_model, run_dir,threshold=0.5):
    """Evaluate PySpark pipeline model."""
    print("--- Evaluating PySpark Model ---")
    
    # Transform test data
    preds = pipeline_model.transform(test_df)
    
    # Extract probability float
    extract_prob = udf(lambda v: float(v[1]), FloatType())
    
    # Collect to pandas
    pdf = preds.select(
        col(label_col).alias("label"), 
        col("prediction"), 
        extract_prob("probability").alias("prob_pos")
    ).toPandas()
    pdf["prediction"] = (pdf["prob_pos"] >= threshold).astype(int)
    _calculate_and_log_artifacts(
        y_true=pdf["label"].values, 
        y_pred=pdf["prediction"].values, 
        y_prob=pdf["prob_pos"].values, 
        label_col=label_col, 
        run_dir=run_dir
    )

def test_model_pandas(test_df, categorical_cols, numerical_cols, label_col, model, run_dir, threshold=0.5):
    """Evaluate pandas sklearn model."""
    print(f"--- Evaluating Pandas Model (Threshold: {threshold}) ---")
    
    X_test = test_df[categorical_cols + numerical_cols].copy()
    y_test = test_df[label_col].values

    # Get prediction probabilities
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Apply custom threshold
        y_pred = (y_prob >= threshold).astype(int)
        
    else:
        print("⚠️ Model lacks predict_proba; using default predict() (Threshold ignored).")
        y_pred = model.predict(X_test)
        y_prob = y_pred  # Fallback: treat binary preds as probs

    _calculate_and_log_artifacts(
        y_true=y_test, 
        y_pred=y_pred, 
        y_prob=y_prob, 
        label_col=label_col, 
        run_dir=run_dir
    )
