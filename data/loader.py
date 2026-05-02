import logging
from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


def create_spark(cores=4, memory="4g"):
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


def load_df(spark, path):
    df = spark.read.option("header", "true").option("inferSchema", "true").csv(path)
    logger.info(f"CSV loaded successfully. Total rows: {df.count()}")
    return df
