import logging
import os

from pyspark.sql.types import (
    StructType, StructField, IntegerType, StringType, DoubleType,
)
from pyspark.sql.functions import col, to_date, regexp_extract

logger = logging.getLogger(__name__)

FLIGHT_SCHEMA = StructType([
    StructField("Year", IntegerType(), True),
    StructField("Quarter", IntegerType(), True),
    StructField("Month", IntegerType(), True),
    StructField("DayofMonth", IntegerType(), True),
    StructField("DayOfWeek", IntegerType(), True),
    StructField("FlightDate", StringType(), True),
    StructField("DOT_ID_Operating_Airline", StringType(), True),
    StructField("Tail_Number", StringType(), True),
    StructField("Flight_Number_Operating_Airline", StringType(), True),
    StructField("OriginAirportID", IntegerType(), True),
    StructField("OriginCityMarketID", IntegerType(), True),
    StructField("DestAirportID", IntegerType(), True),
    StructField("DestCityMarketID", StringType(), True),
    StructField("CRSDepTime", StringType(), True),
    StructField("DepDelayMinutes", DoubleType(), True),
    StructField("DepDel15", StringType(), True),
    StructField("DepartureDelayGroups", StringType(), True),
    StructField("DepTimeBlk", StringType(), True),
    StructField("CRSArrTime", StringType(), True),
    StructField("ArrDelayMinutes", DoubleType(), True),
    StructField("ArrDel15", StringType(), True),
    StructField("ArrivalDelayGroups", StringType(), True),
    StructField("ArrTimeBlk", StringType(), True),
    StructField("Cancelled", DoubleType(), True),
    StructField("CancellationCode", StringType(), True),
    StructField("CRSElapsedTime", DoubleType(), True),
    StructField("ActualElapsedTime", DoubleType(), True),
    StructField("Distance", StringType(), True),
    StructField("DistanceGroup", StringType(), True),
    StructField("CarrierDelay", DoubleType(), True),
    StructField("WeatherDelay", DoubleType(), True),
    StructField("NASDelay", DoubleType(), True),
    StructField("SecurityDelay", StringType(), True),
    StructField("LateAircraftDelay", StringType(), True),
])

WEATHER_SCHEMA = StructType([
    StructField("st_abb", StringType(), True),
    StructField("st_code", IntegerType(), True),
    StructField("county_name", StringType(), True),
    StructField("fips", IntegerType(), True),
    StructField("date", IntegerType(), True),
    StructField("stability", StringType(), True),
    StructField("tavg", DoubleType(), True),
    StructField("ppt", DoubleType(), True),
])


def load_bronze_flight(spark, raw_dir, years=range(2021, 2026)):
    """Read yearly flight CSVs with the explicit schema and union them.

    A supplied schema + header=True renames BTS 'Reporting' columns to
    'Operating' positionally. FlightDate is parsed to a DateType.
    """
    dfs = []
    for year in years:
        path = os.path.join(raw_dir, f"{year}.csv")
        logger.info(f"Reading bronze flight: {path}")
        dfs.append(
            spark.read.option("header", True).schema(FLIGHT_SCHEMA).csv(path)
        )
    df = dfs[0]
    for other in dfs[1:]:
        df = df.unionByName(other)
    return df.withColumn("FlightDate", to_date(col("FlightDate"), "yyyy-MM-dd"))


def load_bronze_weather(spark, raw_dir):
    path = os.path.join(raw_dir, "weater_data.csv")
    logger.info(f"Reading bronze weather: {path}")
    return spark.read.option("header", True).schema(WEATHER_SCHEMA).csv(path)


def load_bronze_city_market_lut(spark, raw_dir):
    """Read the city-market lookup and extract City/State from Description."""
    path = os.path.join(raw_dir, "LookUpTable", "L_CITY_MARKET_ID.csv")
    logger.info(f"Reading bronze city-market LUT: {path}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(path)
    df = (df
          .withColumn("City", regexp_extract("Description", r"([^,]+),", 1))
          .withColumn("State", regexp_extract("Description", r",\s*([A-Z]{2})", 1)))
    return df.filter(col("State") != "")


def load_bronze_uscities(spark, raw_dir):
    """Read uscities and keep only city and county_fips."""
    path = os.path.join(raw_dir, "uscities.csv")
    logger.info(f"Reading bronze uscities: {path}")
    df = spark.read.option("header", True).option("inferSchema", True).csv(path)
    return df.select("city", "county_fips")
