import logging
from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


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


def load_df(spark, path):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    logger.info(f"CSV loaded successfully. Total rows: {df.count()}")
    return df
