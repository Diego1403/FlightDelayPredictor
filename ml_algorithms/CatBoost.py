import os
import io
import optuna
import pandas as pd
import numpy as np
import logging
from contextlib import redirect_stdout
from collections import defaultdict

from catboost import CatBoostClassifier, Pool
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score, average_precision_score, accuracy_score

def train_catboost(df, categorical_cols, numerical_cols, label_col, logging, run_dir=None, n_trials=20):
    logging.info("=== Starting CatBoost Training (Precision Focused: F-Beta Tuning) ===")

    # Prepare pandas data
    pdf = df.toPandas()
    available_cols = pdf.columns.tolist()

    valid_cats = [c for c in categorical_cols if c in available_cols]
    valid_nums = [c for c in numerical_cols if c in available_cols]

    # Handle missing columns
    missing_cols = set(categorical_cols + numerical_cols) - set(available_cols)
    if missing_cols:
        logging.warning(f"The following columns are missing and will be excluded: {missing_cols}")

    # Cast to strings
    for c in valid_cats:
        pdf[c] = pdf[c].astype(str)

    X = pdf[valid_cats + valid_nums]
    y = pdf[label_col]

    # Split the data
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, random_state=42, stratify=y_train_full
    )
    
    cat_feature_indices = [X.columns.get_loc(c) for c in valid_cats]

    logging.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_catboost_trials.csv")

    # Tune with Optuna
    def objective(trial):
        params = {
            "iterations": trial.suggest_int("iterations", 500, 2000),
            "depth": trial.suggest_int("depth", 4, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "l2_leaf_reg": trial.suggest_int("l2_leaf_reg", 1, 10),
            "auto_class_weights": "Balanced",
            "loss_function": "Logloss",
            "eval_metric": "PRAUC",
            "verbose": False,
            "random_seed": 42
        }

        model = CatBoostClassifier(**params, cat_features=cat_feature_indices)
        
        model.fit(
            X_train, y_train,
            eval_set=(X_val, y_val),
            early_stopping_rounds=50,
            use_best_model=True
        )

        # Evaluate PR-AUC metric
        y_val_prob = model.predict_proba(X_val)[:, 1]
        pr_auc = average_precision_score(y_val, y_val_prob)
        
        return pr_auc

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    logging.info(f"Best Params found: {best_params}")

    if run_dir:
        trials_df = study.trials_dataframe()
        trials_df.to_csv(trial_csv_path, index=False)

    # Train final model
    final_cb = CatBoostClassifier(
        **best_params,
        auto_class_weights="Balanced",
        eval_metric="PRAUC",
        verbose=False,
        cat_features=cat_feature_indices,
        random_seed=42
    )

    # Suppress training output
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        final_cb.fit(
            X_train_full, y_train_full,
            eval_set=(X_test, y_test),
            early_stopping_rounds=100,
            use_best_model=True
        )

    # Tune decision threshold
    y_test_probs = final_cb.predict_proba(X_test)[:, 1]
    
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
        importances = final_cb.get_feature_importance()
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

    return final_cb, test_ret_df, best_thr
