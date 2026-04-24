import os

import joblib
import optuna
from xgboost import XGBClassifier
from sklearn.metrics import average_precision_score

from ml_algorithms._pandas_helpers import prepare_pandas_data, evaluate_and_save


def _encode_frames(train_pdf, val_pdf, test_pdf, valid_cats):
    """Integer-encode categoricals with maps fitted on train only.

    Categories unseen at train time encode to -1, so validation/test rows
    can never inform the encoding.
    """
    maps = {
        c: {v: i for i, v in enumerate(sorted(train_pdf[c].unique()))}
        for c in valid_cats
    }
    encoded = []
    for pdf in (train_pdf, val_pdf, test_pdf):
        pdf = pdf.copy()
        for c in valid_cats:
            pdf[c] = pdf[c].map(maps[c]).fillna(-1).astype(int)
        encoded.append(pdf)
    return tuple(encoded), maps


def train_xgboost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                  label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting XGBoost Training (Precision Focused: F-Beta Tuning) ===")

    splits, category_maps = prepare_pandas_data(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col,
        logger, encode_fn=_encode_frames
    )
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    pos_count = int(y_train.sum())
    neg_count = len(y_train) - pos_count
    pos_weight = neg_count / pos_count
    logger.info(f"Computed scale_pos_weight: {pos_weight:.4f}")
    logger.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_xgboost_trials.csv")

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
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        y_val_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_val_prob)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    best_params["scale_pos_weight"] = pos_weight
    best_params["early_stopping_rounds"] = 50
    logger.info(f"Best Params found: {best_params}")

    if run_dir:
        study.trials_dataframe().to_csv(trial_csv_path, index=False)

    # Final fit: train split only, early stopping on VALIDATION (never test)
    final_xgb = XGBClassifier(
        **best_params,
        random_state=42,
        tree_method="hist",
        eval_metric="logloss"
    )
    final_xgb.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        verbose=False
    )

    if run_dir and category_maps:
        joblib.dump(category_maps, os.path.join(run_dir, "category_maps.pkl"))

    importances = final_xgb.feature_importances_
    test_ret_df, best_thr = evaluate_and_save(
        final_xgb, splits, importances, run_dir, label_col, logger
    )

    return final_xgb, test_ret_df, best_thr
