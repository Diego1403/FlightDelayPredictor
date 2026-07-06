import logging
import os
import sys

from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def create_spark(cores=4, memory="4g"):

    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    spark = (
        SparkSession.builder
        .appName("FlightDelayPrediction")
        .master(f"local[{cores}]")
        .config("spark.driver.memory", memory)
        .config("spark.executor.memory", memory)
        .config("spark.executor.memoryOverhead", "1g")
        .config("spark.sql.shuffle.partitions", "64")
        .config("spark.python.worker.memory", "512m")
        .config("spark.python.worker.faulthandler.enabled", "true")
        .getOrCreate()
    )
    return spark
