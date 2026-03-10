from pyspark.sql import functions as F
from pyspark.sql.functions import col, lit


def enrich_with_aircraft_data(df, spark, tail_numbers_path):
    df_tail_numbers = spark.read.option("header", "true").option("inferSchema", "true").csv(tail_numbers_path)

    df_tail_numbers = df_tail_numbers.withColumn(
        "Join_Key",
        F.concat(lit("N"), F.trim(col("N-NUMBER")))
    ).select('YEAR MFR', 'MFR MDL CODE', 'ENG MFR MDL', 'TYPE ENGINE', "Join_Key")

    df_joined = df.join(
        df_tail_numbers,
        df.Tail_Number == df_tail_numbers.Join_Key,
        "left"
    )

    return df_joined.drop("Join_Key")
