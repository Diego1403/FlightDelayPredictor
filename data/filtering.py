from pyspark.sql import functions as F


def filter_top_airports(df, n=64):
    top_origins = [row["OriginAirportID"] for row in df.groupBy("OriginAirportID")
                   .count()
                   .orderBy(F.col("count").desc())
                   .limit(n)
                   .select("OriginAirportID")
                   .collect()]

    top_dests = [row["DestAirportID"] for row in df.groupBy("DestAirportID")
                 .count()
                 .orderBy(F.col("count").desc())
                 .limit(n)
                 .select("DestAirportID")
                 .collect()]

    df_filtered = df.filter(
        (F.col("OriginAirportID").isin(top_origins)) &
        (F.col("DestAirportID").isin(top_dests))
    )

    original_count = df.count()
    new_count = df_filtered.count()
    reduction = (1 - (new_count / original_count)) * 100
    print(f"Original Rows: {original_count:,}")
    print(f"Filtered Rows: {new_count:,}")
    print(f"Data Reduced by: {reduction:.2f}%")

    return df_filtered


def filter_top_tail_numbers(df, n=500):
    top_tails_rows = (df.groupBy("Tail_Number")
                      .count()
                      .orderBy(F.col("count").desc())
                      .limit(n)
                      .collect())

    top_tails_list = [row['Tail_Number'] for row in top_tails_rows]

    return df.filter(F.col("Tail_Number").isin(top_tails_list))
