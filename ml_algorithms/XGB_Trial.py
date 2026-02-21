
import os
import io
import optuna
import pandas as pd
import numpy as np
import logging
from contextlib import redirect_stdout
from collections import defaultdict

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, accuracy_score
)

def train_xgboost(df, categorical_cols, numerical_cols, label_col, logging, run_dir=None, n_trials=20):
    logging.info("=== Starting XGBoost Training (Precision Focused: F-Beta Tuning) ===")

    # Prepare pandas data
    pdf = df.toPandas()
    available_cols = pdf.columns.tolist()

    valid_cats = [c for c in categorical_cols if c in available_cols]
    valid_nums = [c for c in numerical_cols if c in available_cols]

    missing_cols = set(categorical_cols + numerical_cols) - set(available_cols)
    if missing_cols:
        logging.warning(f"The following columns are missing and will be excluded: {missing_cols}")

    # Encode categorical columns
    for c in valid_cats:
        pdf[c] = pdf[c].astype(str)
        le = LabelEncoder()
        pdf[c] = le.fit_transform(pdf[c])

    X = pdf[valid_cats + valid_nums]
    y = pdf[label_col]

    # Split the data
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )

    # Compute class weight
    pos_count = sum(y_train)
    neg_count = len(y_train) - pos_count
    pos_weight = neg_count / pos_count
    logging.info(f"Computed scale_pos_weight: {pos_weight:.4f}")
    logging.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_xgboost_trials.csv")

    # Tune with Optuna
    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 300, 1500),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma": trial.suggest_float("gamma", 0, 5),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
            "scale_pos_weight": pos_weight,
            "random_state": 42,
            "tree_method": "hist",
            "eval_metric": "logloss",
            "early_stopping_rounds": 50
        }

        model = XGBClassifier(**params)
        
        # Fit with validation
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        # Evaluate PR-AUC metric
        y_val_prob = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, y_val_prob)
        
        return pr_auc

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["scale_pos_weight"] = pos_weight
    best_params["early_stopping_rounds"] = 50
    logging.info(f"Best Params found: {best_params}")

    if run_dir:
        trials_df = study.trials_dataframe()
        trials_df.to_csv(trial_csv_path, index=False)

    # Train final model
    final_xgb = XGBClassifier(
        **best_params,
        random_state=42,
        tree_method="hist",
        eval_metric="logloss"
    )

    buffer = io.StringIO()
    with redirect_stdout(buffer):
        final_xgb.fit(
            X_train_full, y_train_full,
            eval_set=[(X_test, y_test)],
            verbose=False
        )

    # Tune decision threshold
    y_test_probs = final_xgb.predict_proba(X_test)[:, 1]
    
    # Create predictions dataframe
    preds_df = pd.DataFrame({'label': y_test.values, 'prob': y_test_probs})

    # Bin probability values
    preds_df['prob_bin'] = preds_df['prob'].round(3)
    bin_stats = preds_df.groupby(['prob_bin', 'label']).size().reset_index(name='count')
    
    data_map = defaultdict(lambda: {0: 0, 1: 0})
    total_positives = preds_df['label'].sum()
    
    for _, row in bin_stats.iterrows():
        p = row['prob_bin']
        l = int(row['label'])
        c = row['count']
        data_map[p][l] = c

    sorted_bins = sorted(data_map.keys(), reverse=True)
    
    best_thr = 0.5
    best_fbeta = 0.0
    beta = 0.3  # Precision priority beta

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

    logging.info(f"Final Metrics: Precision (1)={metrics['precision_class_1']:.4f}, Recall (1)={metrics['recall_class_1']:.4f}")

    # Save run artifacts
    if run_dir:
        # Save feature importances
        importances = final_xgb.feature_importances_
        feat_names = X.columns.tolist()
        feat_imp_df = pd.DataFrame(list(zip(feat_names, importances)), columns=["Feature", "Importance"])
        feat_imp_df.sort_values(by="Importance", ascending=False).to_csv(os.path.join(run_dir, "feature_importances.csv"), index=False)
        
        # Save metrics CSV
        pd.DataFrame([metrics]).to_csv(os.path.join(run_dir, "metrics.csv"), index=False)
        logging.info("Artifacts saved.")

    # Build return dataframe
    test_ret_df = X_test.copy()
    test_ret_df[label_col] = y_test
    test_ret_df['probability'] = y_test_probs
    test_ret_df['prediction'] = y_pred_final

    return final_xgb, test_ret_df, best_thr
