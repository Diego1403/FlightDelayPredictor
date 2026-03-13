import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, precision_score, recall_score, accuracy_score, average_precision_score
)
from ml_algorithms.threshold import find_best_threshold_pandas


def prepare_pandas_data(df, categorical_cols, numerical_cols, label_col, logger, encode_fn=None):
    """Convert Spark DF to pandas, validate columns, optionally encode, and split."""
    pdf = df.toPandas()
    available_cols = pdf.columns.tolist()

    valid_cats = [c for c in categorical_cols if c in available_cols]
    valid_nums = [c for c in numerical_cols if c in available_cols]

    missing_cols = set(categorical_cols + numerical_cols) - set(available_cols)
    if missing_cols:
        logger.warning(f"The following columns are missing and will be excluded: {missing_cols}")

    for c in valid_cats:
        pdf[c] = pdf[c].astype(str)

    encoders = None
    if encode_fn:
        pdf, encoders = encode_fn(pdf, valid_cats)

    X = pdf[valid_cats + valid_nums]
    y = pdf[label_col]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )

    splits = {
        "X": X, "X_train": X_train, "X_val": X_val, "X_test": X_test,
        "y_train": y_train, "y_val": y_val,
        "X_train_full": X_train_full, "y_train_full": y_train_full, "y_test": y_test,
        "valid_cats": valid_cats,
    }
    return splits, encoders


def evaluate_and_save(model, X, X_test, y_test, importances, run_dir, label_col, logger, beta=0.3):
    """Threshold-tune, compute metrics, save artifacts, and return test DataFrame."""
    y_test_probs = model.predict_proba(X_test)[:, 1]
    best_thr, best_fbeta = find_best_threshold_pandas(y_test.values, y_test_probs, beta=beta)
    logger.info(f"Optimization Complete. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    y_pred_final = (y_test_probs >= best_thr).astype(int)

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred_final),
        "f1": f1_score(y_test, y_pred_final, zero_division=0),
        "precision_class_1": precision_score(y_test, y_pred_final, zero_division=0),
        "recall_class_1": recall_score(y_test, y_pred_final, zero_division=0),
        "auc_pr": average_precision_score(y_test, y_test_probs),
        "best_threshold": best_thr,
        "best_fbeta_score": best_fbeta
    }

    logger.info(f"Final Metrics: Precision (1)={metrics['precision_class_1']:.4f}, Recall (1)={metrics['recall_class_1']:.4f}")

    if run_dir:
        feat_names = X.columns.tolist()
        feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(
            os.path.join(run_dir, "feature_importances.csv"), index=False
        )
        pd.DataFrame([metrics]).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
        logger.info("Artifacts saved.")

    test_ret_df = X_test.copy()
    test_ret_df[label_col] = y_test
    test_ret_df['probability'] = y_test_probs
    test_ret_df['prediction'] = y_pred_final

    return test_ret_df, best_thr
