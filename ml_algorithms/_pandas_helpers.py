import os

import pandas as pd

from ml_algorithms.threshold import find_best_threshold_pandas


def prepare_pandas_data(train_df, val_df, test_df, categorical_cols, numerical_cols,
                        label_col, logger, encode_fn=None):
    """Convert pre-split Spark DFs to pandas, validate columns, optionally encode.

    The split happens upstream (temporal split in main.py); nothing here may
    look at val/test when fitting encoders.
    """
    train_pdf = train_df.toPandas()
    val_pdf = val_df.toPandas()
    test_pdf = test_df.toPandas()

    available_cols = train_pdf.columns.tolist()
    valid_cats = [c for c in categorical_cols if c in available_cols]
    valid_nums = [c for c in numerical_cols if c in available_cols]

    missing_cols = set(categorical_cols + numerical_cols) - set(available_cols)
    if missing_cols:
        logger.warning(f"The following columns are missing and will be excluded: {missing_cols}")

    for pdf in (train_pdf, val_pdf, test_pdf):
        for c in valid_cats:
            pdf[c] = pdf[c].astype(str)

    encoders = None
    if encode_fn:
        (train_pdf, val_pdf, test_pdf), encoders = encode_fn(train_pdf, val_pdf, test_pdf, valid_cats)

    feature_cols = valid_cats + valid_nums
    splits = {
        "X_train": train_pdf[feature_cols], "y_train": train_pdf[label_col],
        "X_val": val_pdf[feature_cols], "y_val": val_pdf[label_col],
        "X_test": test_pdf[feature_cols], "y_test": test_pdf[label_col],
        "valid_cats": valid_cats,
        "feature_cols": feature_cols,
    }
    return splits, encoders


def evaluate_and_save(model, splits, importances, run_dir, label_col, logger, beta=0.3):
    """Tune the threshold on VALIDATION, freeze it, then score the test set once.

    Full test metrics/plots are produced later by evaluation/evaluate.py, which
    owns metrics.csv; here we only persist the tuning result and importances.
    """
    y_val_probs = model.predict_proba(splits["X_val"])[:, 1]
    best_thr, best_fbeta = find_best_threshold_pandas(
        splits["y_val"].to_numpy(), y_val_probs, beta=beta
    )
    logger.info(f"Threshold tuned on validation. Best Thr: {best_thr} | F{beta}: {best_fbeta:.4f}")

    y_test_probs = model.predict_proba(splits["X_test"])[:, 1]
    y_pred_final = (y_test_probs >= best_thr).astype(int)

    if run_dir:
        feat_imp_df = pd.DataFrame(
            list(zip(splits["feature_cols"], importances)), columns=["Feature", "Importance"]
        )
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(
            os.path.join(run_dir, "feature_importances.csv"), index=False
        )
        pd.DataFrame([{
            "best_threshold": best_thr, "best_fbeta_score": best_fbeta, "beta": beta
        }]).to_csv(os.path.join(run_dir, "threshold_tuning.csv"), index=False)
        logger.info("Artifacts saved.")

    test_ret_df = splits["X_test"].copy()
    test_ret_df[label_col] = splits["y_test"].to_numpy()
    test_ret_df["probability"] = y_test_probs
    test_ret_df["prediction"] = y_pred_final
    return test_ret_df, best_thr
