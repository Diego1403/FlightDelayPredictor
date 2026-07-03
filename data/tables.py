import logging
import os
import zipfile
from dataclasses import dataclass

from data.bronze import (
    load_bronze_flight, load_bronze_weather,
    load_bronze_city_market_lut, load_bronze_uscities,
)
from data.silver import bronze_to_silver_flight, silver_join_weather
from data.gold import silver_to_gold

logger = logging.getLogger(__name__)


def medallion_path(tables_dir, layer, name):
    """Path to a medallion table, e.g. datasets/gold/model_ready."""
    return os.path.join(tables_dir, layer, name)


def table_exists(path, fmt):
    """True if a Spark-written table directory with a _SUCCESS marker exists.

    `fmt` is accepted for call-site symmetry with read/write; the _SUCCESS
    marker Spark writes on successful save is format-independent (csv & parquet).
    """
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


@dataclass
class PipelineConfig:
    raw_dir: str
    tables_dir: str
    table_format: str
    rebuild: bool
    tail_numbers_path: str
    max_airports: int
    max_tail_numbers: int


def _load_or_build(spark, cfg, layer, name, build_fn):
    path = medallion_path(cfg.tables_dir, layer, name)
    if not cfg.rebuild and table_exists(path, cfg.table_format):
        logger.info(f"{layer}/{name} table exists; loading.")
        return read_table(spark, path, cfg.table_format)
    df = build_fn()
    write_table(df, path, cfg.table_format)
    return df


def build_or_load_gold(spark, cfg):
    """Return the gold table. If it exists (and not cfg.rebuild), load it
    directly; otherwise build bronze -> silver -> gold, persisting each layer."""
    gold_path = medallion_path(cfg.tables_dir, "gold", "model_ready")
    if not cfg.rebuild and table_exists(gold_path, cfg.table_format):
        logger.info(f"Gold table found at {gold_path}; skipping bronze/silver build.")
        return read_table(spark, gold_path, cfg.table_format)

    logger.info("No gold table (or --rebuild): building medallion from raw.")
    extract_raw_zips(cfg.raw_dir)

    silver_path = medallion_path(cfg.tables_dir, "silver", "flight_weather")
    if not cfg.rebuild and table_exists(silver_path, cfg.table_format):
        logger.info("Silver table exists; loading (skipping bronze).")
        silver = read_table(spark, silver_path, cfg.table_format)
    else:
        flight_b = _load_or_build(spark, cfg, "bronze", "flight",
                                  lambda: load_bronze_flight(spark, cfg.raw_dir))
        weather_b = _load_or_build(spark, cfg, "bronze", "weather",
                                   lambda: load_bronze_weather(spark, cfg.raw_dir))
        lut_b = _load_or_build(spark, cfg, "bronze", "city_market_lut",
                               lambda: load_bronze_city_market_lut(spark, cfg.raw_dir))
        uscities_b = _load_or_build(spark, cfg, "bronze", "uscities",
                                    lambda: load_bronze_uscities(spark, cfg.raw_dir))
        silver = silver_join_weather(
            bronze_to_silver_flight(flight_b), weather_b, uscities_b, lut_b
        )
        write_table(silver, silver_path, cfg.table_format)

    gold = silver_to_gold(
        silver, spark, cfg.tail_numbers_path, cfg.max_airports, cfg.max_tail_numbers
    )
    write_table(gold, gold_path, cfg.table_format)
    return gold
