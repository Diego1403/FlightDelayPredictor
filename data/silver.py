import logging

from pyspark.sql.functions import col, when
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
