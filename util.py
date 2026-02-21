import os
import logging
from datetime import datetime
import joblib
from pyspark.sql import SparkSession
from pyspark.ml import PipelineModel

def create_spark():
    spark = (
        SparkSession.builder
        .appName("FlightDelayPrediction")
        .master("local[4]")
        .config("spark.driver.memory", "4g")
        .config("spark.executor.memory", "4g")
        .config("spark.executor.memoryOverhead", "1g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.python.worker.memory", "512m")
        .config("spark.python.worker.faulthandler.enabled", "true")
        .getOrCreate()
    )
    return spark


def load_df(spark,path):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    print("CSV loaded successfully")
    df.printSchema()
    print("Total rows:", df.count())
    df.show(5)
    return df


def setup_run_folder(model_name="RandomForest"):


    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("runs", f"{model_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    log_file = os.path.join(run_dir, f"{model_name}.log")

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logging.info(f"=== Starting training for {model_name} ===")

    print(f"Run directory created at: {run_dir}")
    return run_dir, logging

import os
import joblib

def save_model(run_dir, model):
    """
    Save either a Spark or non-Spark model to run_dir.
    """
    model_dir = os.path.join(run_dir, "model")

    try:
        model.write().overwrite().save(model_dir)
        print(f"Saved Spark ML model to: {model_dir}")
        return
    except AttributeError:
        # Fallback: assume scikit-learn or XGBoost model
        pass
    except Exception as e:
        print(f"Spark save() failed: {e}. Falling back to joblib.")

    # Fallback: save via joblib (works for XGBClassifier, sklearn, etc.)
    try:
        joblib.dump(model, os.path.join(model_dir, "model.pkl"))
        print(f"Saved XGBoost/sklearn model to: {os.path.join(model_dir, 'model.pkl')}")
    except Exception as e:
        print(f"Failed to save model: {e}")

from pyspark.ml import PipelineModel

def load_spark_model(run_dir):
    # Match the path structure from your save snippet
    model_path = os.path.join(run_dir, "model")
    
    try:
        # Load the model
        model = PipelineModel.load(model_path)
        print(f"✅ Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        print(f"❌ Failed to load Spark model: {e}")
        return None
