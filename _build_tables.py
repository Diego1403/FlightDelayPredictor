"""One-off: build bronze -> silver -> gold medallion in CSV, no training."""
import logging

from data.loader import create_spark
from data.tables import PipelineConfig, build_or_load_gold

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

spark = create_spark(cores=4, memory="4g")
spark.sparkContext.setLogLevel("ERROR")

cfg = PipelineConfig(
    raw_dir="datasets/Raw",
    tables_dir="datasets",
    table_format="csv",
    rebuild=True,  
    tail_numbers_path="datasets/Raw/Tailnumber_lookup.csv",
    max_airports=64,
    max_tail_numbers=500,
)

gold = build_or_load_gold(spark, cfg)
print("Gold rows:", gold.count())
spark.stop()
