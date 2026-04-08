import logging

from pyspark.sql import Window, functions as F
from pyspark.sql.functions import col, lit

logger = logging.getLogger(__name__)

_BASE_CAT_COLS = [
    'Month', 'Quarter', 'DepTimeBlk', 'ArrTimeBlk', 'City', 'DayofMonth',
    'DayOfWeek', 'DOT_ID_Operating_Airline', 'OriginAirportID', 'DestAirportID',
    'DistanceGroup', 'ppt_label', 'tavg_label', 'IsUSHoliday', 'FrioExtremo',
]

_AIRCRAFT_RAW_COLS = ['YEAR MFR', 'MFR MDL CODE', 'ENG MFR MDL', 'TYPE ENGINE']

_AIRCRAFT_FEATURE_COLS = ['TYPE ENGINE', 'ENG_MFR_MDL', 'MFR_MDL_CODE', 'Aircraft_Age']

_NUM_COLS = ['ppt', 'tavg', 'Distance', 'Prior_Block_Avg_Delay']


def add_prior_block_features(df):
    daily_block_stats = df.groupBy(
        "Year", "Month", "DayofMonth", "OriginAirportID", "DepTimeBlk"
    ).agg(
        F.count("*").alias("Block_Flight_Count"),
        F.sum("DepDelayMinutes").alias("Block_Total_Delay"),
        F.avg("DepDelayMinutes").alias("Block_Avg_Delay")
    )

    window_spec = Window.partitionBy(
        "Year", "Month", "DayofMonth", "OriginAirportID"
    ).orderBy("DepTimeBlk")

    feature_df = daily_block_stats.withColumn(
        "Prior_Block_Count",
        F.lag("Block_Flight_Count", 1, 0).over(window_spec)
    ).withColumn(
        "Prior_Block_Total_Delay",
        F.lag("Block_Total_Delay", 1, 0).over(window_spec)
    ).withColumn(
        "Prior_Block_Avg_Delay",
        F.lag("Block_Avg_Delay", 1, 0).over(window_spec)
    )

    feature_df = feature_df.select(
        "Year", "Month", "DayofMonth", "OriginAirportID", "DepTimeBlk",
        "Prior_Block_Count", "Prior_Block_Total_Delay", "Prior_Block_Avg_Delay"
    ).na.fill(0)

    return df.join(
        feature_df,
        on=["Year", "Month", "DayofMonth", "OriginAirportID", "DepTimeBlk"],
        how="left"
    )


def get_model_dataframe(df, label_col="DepDel15"):
    cat_cols = _BASE_CAT_COLS + ['Tail_Number']
    required_cols = list(set(cat_cols + _NUM_COLS + _AIRCRAFT_RAW_COLS + ['Year', label_col]))

    df_selected = df.select(*required_cols)
    before = df_selected.count()
    df_model = df_selected.na.drop()
    after = df_model.count()
    logger.info(
        f"Dropped {before - after} of {before} rows ({(before - after) / max(before, 1):.2%}) "
        f"due to nulls (mostly failed FAA tail-number joins)"
    )

    df_model = df_model.withColumn(
        "Aircraft_Age",
        F.coalesce(
            col("Year") - F.expr("try_cast(trim(`YEAR MFR`) as int)"),
            lit(0)
        )
    )

    df_model = df_model.withColumn("MFR_MDL_CODE", col("MFR MDL CODE").cast("string")) \
                       .withColumn("ENG_MFR_MDL", col("ENG MFR MDL").cast("string")) \
                       .withColumn("TYPE ENGINE", col("TYPE ENGINE").cast("string"))

    df_model = df_model.drop("YEAR MFR", "Year")

    return df_model


def get_feature_columns():
    cat_cols = _BASE_CAT_COLS + _AIRCRAFT_FEATURE_COLS
    return cat_cols, list(_NUM_COLS)
