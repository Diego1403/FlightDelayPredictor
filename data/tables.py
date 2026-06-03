import logging
import os
import zipfile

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


def extract_raw_zips(raw_dir):
    """Extract the two raw archives into raw_dir if their CSVs are not present.

    LookUpTable.zip -> LookUpTable/L_CITY_MARKET_ID.csv (and siblings)
    simplemaps_uscities_basicv1.90.zip -> uscities.csv
    """
    lut_csv = os.path.join(raw_dir, "LookUpTable", "L_CITY_MARKET_ID.csv")
    lut_zip = os.path.join(raw_dir, "LookUpTable.zip")
    if not os.path.exists(lut_csv) and os.path.exists(lut_zip):
        logger.info(f"Extracting {lut_zip}")
        with zipfile.ZipFile(lut_zip) as z:
            z.extractall(raw_dir)

    cities_csv = os.path.join(raw_dir, "uscities.csv")
    cities_zip = os.path.join(raw_dir, "simplemaps_uscities_basicv1.90.zip")
    if not os.path.exists(cities_csv) and os.path.exists(cities_zip):
        logger.info(f"Extracting uscities.csv from {cities_zip}")
        with zipfile.ZipFile(cities_zip) as z:
            z.extract("uscities.csv", raw_dir)
