import logging
import os

logger = logging.getLogger(__name__)


def medallion_path(tables_dir, layer, name):
    """Path to a medallion table, e.g. datasets/gold/model_ready."""
    return os.path.join(tables_dir, layer, name)


def table_exists(path, fmt):
    """True if a Spark-written table directory with a _SUCCESS marker exists."""
    return os.path.isdir(path) and os.path.exists(os.path.join(path, "_SUCCESS"))


def write_table(df, path, fmt):
    """Persist a DataFrame as csv or parquet, overwriting any existing table."""
    writer = df.write.mode("overwrite").format(fmt)
    if fmt == "csv":
        writer = writer.option("header", "true")
    writer.save(path)
    logger.info(f"Wrote {fmt} table to {path}")


def read_table(spark, path, fmt):
    """Read a csv or parquet table written by write_table."""
    reader = spark.read.format(fmt)
    if fmt == "csv":
        reader = reader.option("header", "true").option("inferSchema", "true")
    return reader.load(path)
