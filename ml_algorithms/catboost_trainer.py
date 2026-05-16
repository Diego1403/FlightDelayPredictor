import os

import optuna
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from ml_algorithms._pandas_helpers import prepare_pandas_data, evaluate_and_save


def train_catboost(train_df, val_df, test_df, categorical_cols, numerical_cols,
                   label_col, logger, run_dir=None, n_trials=20):
    logger.info("=== Starting CatBoost Training (Precision Focused: F-Beta Tuning) ===")

    splits, _ = prepare_pandas_data(
        train_df, val_df, test_df, categorical_cols, numerical_cols, label_col, logger
    )
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]

    cat_feature_indices = [splits["feature_cols"].index(c) for c in splits["valid_cats"]]
    logger.info(f"Training rows: {len(X_train)}")

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        trial_csv_path = os.path.join(run_dir, "optuna_catboost_trials.csv")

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

        y_val_prob = model.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, y_val_prob)

    study = optuna.create_study(
        direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)

    best_params = study.best_params
    logger.info(f"Best Params found: {best_params}")

    if run_dir:
        study.trials_dataframe().to_csv(trial_csv_path, index=False)

    # Final fit: train split only, early stopping on VALIDATION (never test)
    final_cb = CatBoostClassifier(
        **best_params,
        auto_class_weights="Balanced",
        eval_metric="PRAUC",
        verbose=False,
        cat_features=cat_feature_indices,
        random_seed=42
    )
    final_cb.fit(
        X_train, y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
        use_best_model=True
    )

    importances = final_cb.get_feature_importance()
    test_ret_df, best_thr = evaluate_and_save(
        final_cb, splits, importances, run_dir, label_col, logger
    )

    return final_cb, test_ret_df, best_thr
