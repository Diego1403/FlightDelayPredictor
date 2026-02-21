from ml_algorithms.XGB_Trial import train_xgboost
from util import *
from ml_algorithms.CatBoost import train_catboost
from ml_algorithms.GBT_Trial import train_gradient_boost
from ml_algorithms.evaluation.Evaluate_model import test_model, test_model_pandas
from ml_algorithms.RF_Trial import train_random_forest

nTrials = 1

def run_xgboost(categorical_cols, numerical_cols, label_col, df):
    run_dir, logging = setup_run_folder("XGBoost")

    print("Training XGBoost model...")
    model, test_df, best_thr = train_xgboost(df, categorical_cols, numerical_cols, label_col, logging, run_dir=run_dir,n_trials=nTrials)
#    test_df=test_df.toPandas()

    print("Evaluating model...")
    # FIX 1: Added 'threshold='
    test_model_pandas(
        test_df=test_df,
        categorical_cols=categorical_cols,
        numerical_cols=numerical_cols,
        label_col=label_col,
        model=model,
        run_dir=run_dir,
        threshold=best_thr 
    )

    save_model(run_dir, model)
    del model
    print(f"Stored in: {run_dir}")


def run_gradient_boost(categorical_cols, numerical_cols, label_col, df):
    run_dir, logging = setup_run_folder("GradientBoost")

    # Train model (capture the threshold)
    print("Training Gradient Boost model...")
    model, test_df, best_thr = train_gradient_boost(
        df, categorical_cols, numerical_cols, label_col, logging, run_dir=run_dir, n_trials=nTrials
    )

    logging.info(f"Applying optimized threshold: {best_thr}")

    # Evaluate model (pass the threshold)
    print("Evaluating model...")
    test_model(
        test_df=test_df,
        label_col=label_col,
        pipeline_model=model,
        run_dir=run_dir,
        threshold=best_thr
    )

    # Save the model
    save_model(run_dir, model)
    del model
    print(f"Stored in: {run_dir}")

def run_catboost(categorical_cols, numerical_cols, label_col, df):
    run_dir, logging = setup_run_folder("CatBoost")

    print("Training CatBoost model...")
    model, test_df, best_thr = train_catboost(df, categorical_cols, numerical_cols, label_col, logging, run_dir=run_dir,n_trials=nTrials)
#    test_df = test_df.toPandas()

    print("Evaluating model...")
    # FIX 2: Added 'threshold='
    test_model_pandas(
        test_df=test_df,
        categorical_cols=categorical_cols,
        numerical_cols=numerical_cols,
        label_col=label_col,
        model=model,
        run_dir=run_dir,
        threshold=best_thr
    )

    save_model(run_dir, model)
    del model
    print(f"Stored in: {run_dir}")

def run_random_forest(categorical_cols,numerical_cols,label_col,df):
    run_dir, logging = setup_run_folder("RandomForest")

    # Train model
    print("Training Random Forest model...")
    model, test_df, best_thr = train_random_forest(
        df,
        categorical_cols,
        numerical_cols,
        label_col,
        logging=logging
        ,n_trials=nTrials
    )


    # Evaluate and save results in the same run folder
    print("Evaluating model...")
    # FIX 3: Added 'threshold='
    test_model(
        test_df=test_df,
        label_col=label_col,
        pipeline_model=model,
        run_dir=run_dir,
        threshold=best_thr
    )

    #Save the model
    save_model(run_dir,model)

    print(f"Stored in: {run_dir}")
