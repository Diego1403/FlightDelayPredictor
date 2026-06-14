import logging
from datetime import datetime

import holidays

from pyspark.sql.functions import col, when
from pyspark.sql.functions import round as spark_round, date_format, lit, to_date, udf
from pyspark.sql.types import IntegerType, FloatType

logger = logging.getLogger(__name__)

_INT_COLUMNS = [
    "DOT_ID_Operating_Airline", "Flight_Number_Operating_Airline", "DestCityMarketID",
    "CRSDepTime", "DepDelayMinutes", "DepartureDelayGroups", "DepDel15", "CRSArrTime",
    "ArrDelayMinutes", "ArrivalDelayGroups", "ArrDel15", "Cancelled", "CRSElapsedTime",
    "ActualElapsedTime", "Distance", "DistanceGroup", "CarrierDelay", "WeatherDelay",
    "NASDelay", "SecurityDelay", "LateAircraftDelay",
]

_DELAY_COLUMNS = [
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]


def bronze_to_silver_flight(df):
    """Clean the bronze flight table: cast numerics, zero-fill absent delay
    components, drop cancelled flights and arrival-only columns, drop nulls."""
    df = df.filter(col("CRSDepTime").isNotNull())

    for name in _INT_COLUMNS:
        df = df.withColumn(name, col(name).cast(FloatType()).cast(IntegerType()))

    for name in _DELAY_COLUMNS:
        df = df.withColumn(
            name,
            when((col(name).isNull()) & (col("DepDelayMinutes") == 0), 0).otherwise(col(name)),
        )

    df = df.filter(col("Cancelled") != 1)
    df = df.drop("ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
                 "CancellationCode", "Cancelled")
    return df.na.drop()


_US_HOLIDAYS = holidays.US()


def _is_us_holiday(flight_date_int):
    """1 if the yyyyMMdd integer date is a US federal holiday, else 0."""
    try:
        date_obj = datetime.strptime(str(flight_date_int), "%Y%m%d").date()
        return 1 if date_obj in _US_HOLIDAYS else 0
    except Exception:
        return 0


_is_us_holiday_udf = udf(_is_us_holiday, IntegerType())


def silver_join_weather(flight_df, weather_df, uscities_df, city_market_lut_df):
    """Join cleaned flights with weather (via county fips + city-market LUT),
    add weather labels, FrioExtremo, and IsUSHoliday. Returns the model-input
    silver table (== the historical FlightData_Silver)."""
    uscities_df = uscities_df.select("city", "county_fips").withColumnRenamed("city", "CityAux")

    weather_df = weather_df.join(
        uscities_df, weather_df.fips == uscities_df.county_fips, "inner"
    ).drop("county_fips", "st_code", "county_name", "stability")

    weather_df = weather_df.withColumn("date_formatted", to_date(col("date"), "yyyyMMdd"))

    weather_df = city_market_lut_df.join(
        weather_df, city_market_lut_df.City == weather_df.CityAux, "inner"
    ).drop("Description", "fips", "date")

    weather_df = weather_df.dropDuplicates(["Code", "date_formatted"])

    flight_df = flight_df.join(
        weather_df,
        (flight_df.OriginCityMarketID == weather_df.Code)
        & (flight_df.FlightDate == weather_df.date_formatted),
        "inner",
    ).drop("date_formatted")
    flight_df = flight_df.drop("CityAux", "Code")

    flight_df = (flight_df
        .withColumn("tavg", spark_round(col("tavg")).cast("int"))
        .withColumn("ppt", spark_round(col("ppt")).cast("int")))
    flight_df = flight_df.withColumn(
        "FlightDate", date_format(col("FlightDate"), "yyyyMMdd").cast("int")
    )
    flight_df = flight_df.dropna()

    interval_size = 5
    flight_df = flight_df.withColumn("ppt_label", ((col("ppt") / interval_size) + 1).cast("int"))
    flight_df = flight_df.withColumn("tavg_label", ((col("tavg") / interval_size) + 1).cast("int"))
    flight_df = flight_df.withColumn("FrioExtremo", when(col("tavg") < -5, lit(1)).otherwise(0))
    flight_df = flight_df.withColumn("IsUSHoliday", _is_us_holiday_udf(col("FlightDate")))
    return flight_df
