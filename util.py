import os
import logging
from datetime import datetime
import joblib
from pyspark.ml import PipelineModel

module_logger = logging.getLogger(__name__)


def setup_run_folder(model_name="RandomForest"):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("runs", f"{model_name}_{timestamp}")
    os.makedirs(run_dir, exist_ok=True)

    log_file = os.path.join(run_dir, f"{model_name}.log")

    logger = logging.getLogger(model_name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")

    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    logger.info(f"=== Starting training for {model_name} ===")

    logger.info(f"Run directory created at: {run_dir}")
    return run_dir, logger


def save_model(run_dir, model):
    model_dir = os.path.join(run_dir, "model")

    try:
        model.write().overwrite().save(model_dir)
        module_logger.info(f"Saved Spark ML model to: {model_dir}")
        return
    except AttributeError:
        pass
    except Exception as e:
        module_logger.info(f"Spark save() failed: {e}. Falling back to joblib.")

    try:
        os.makedirs(model_dir, exist_ok=True)
        joblib.dump(model, os.path.join(model_dir, "model.pkl"))
        module_logger.info(f"Saved XGBoost/sklearn model to: {os.path.join(model_dir, 'model.pkl')}")
    except Exception as e:
        module_logger.info(f"Failed to save model: {e}")


def load_spark_model(run_dir):
    model_path = os.path.join(run_dir, "model")

    try:
        model = PipelineModel.load(model_path)
        module_logger.info(f"Model loaded successfully from: {model_path}")
        return model
    except Exception as e:
        module_logger.info(f"Failed to load Spark model: {e}")
        return None
