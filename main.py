from pyspark.storagelevel import StorageLevel
from ml_algorithms.evaluation.Evaluate_FinalMode import evaluate_and_plot
from runners.runners import *
from pyspark.storagelevel import StorageLevel

from util import *
def main():
    from pyspark.sql import functions as F
    from pyspark.sql.functions import col, lit


    spark = create_spark()
    label_col = "DepDel15"
    spark.sparkContext.setLogLevel("ERROR")
    # Load dataset
    csv_route = "datasets/FlightData_Silver.csv"
    df = load_df(spark, csv_route)
    #df_full = load_df(spark, "datasets/FlightData_Silver_Full.csv")

    df.write.mode("overwrite").parquet("FlightDataParquete")
    df = spark.read.parquet("FlightDataParquete")

    df_tail_numbers = load_df(spark,"datasets/Tailnumber_lookup.csv")

    df_tail_numbers = df_tail_numbers.withColumn(
        "Join_Key",
        F.concat(lit("N"), F.trim(col("N-NUMBER")))
    ).select('YEAR MFR', 'MFR MDL CODE', 'ENG MFR MDL', 'TYPE ENGINE',"Join_Key")

# Step B: Perform the Join
# We use a 'left' join to keep all flights, even if the tail number isn't in the registry
    df_joined = df.join(
        df_tail_numbers,
        df.Tail_Number == df_tail_numbers.Join_Key,
        "left"
    )

    df_final = df_joined.drop("Join_Key")
# Show results
#    df_final.show()
    df_final.write.mode("overwrite").parquet("FlightData_WithTialParquete")


    df = spark.read.parquet("FlightData_WithTialParquete")
    from pyspark.sql.functions import col, when

    df.show()
    df.printSchema()


    #Conjunto de prueba guardar
#    df = df.sample(0.01,seed=42)
#    df.write.mode("overwrite").parquet("prueba_df")
   #conjunto de prueba ejecutar
#    df = spark.read.parquet("prueba_df")
    from pyspark.sql.functions import col, concat, lit, desc
#-----------------------------------------------------------------
# 1. Create a 'Route' identifier column (OriginID-DestID)
# Casting to string ensures we concatenate the IDs, not add them
#    df = df.withColumn("Route", concat(col("OriginAirportID").cast("string"), lit("-"), col("DestAirportID").cast("string")))
# 2. Identify the Top 64 Routes by flight volume
#    top_routes_df = (df.groupBy("Route")
#                 .count()
#                 .orderBy(col("count").desc())
#                 .limit(63))

# 3. Extract the list of routes into a local Python list
# (Collecting 64 strings is very fast and efficient)
#    top_64_list = [row['Route'] for row in top_routes_df.collect()]

# 4. Filter the original DataFrame to include ONLY these routes
#    df = df.filter(col("Route").isin(top_64_list))

    import pyspark.sql.functions as F

    # 1. Identify the Top 64 Origin Airport IDs
    top_origins_list = [row["OriginAirportID"] for row in df.groupBy("OriginAirportID")
                        .count()
                        .orderBy(F.col("count").desc())
                        .limit(64)
                        .select("OriginAirportID")
                        .collect()]

    # 2. Identify the Top 64 Destination Airport IDs
    top_dests_list = [row["DestAirportID"] for row in df.groupBy("DestAirportID")
                      .count()
                      .orderBy(F.col("count").desc())
                      .limit(64)
                      .select("DestAirportID")
                      .collect()]
    # 3. Filter the DataFrame
    # Only keep rows where Origin IS IN the top list AND Dest IS IN the top list
    df_filtered = df.filter(
        (F.col("OriginAirportID").isin(top_origins_list)) &
        (F.col("DestAirportID").isin(top_dests_list))
    )
    # 4. Verify the reduction
    original_count = df.count()
    new_count = df_filtered.count()
    reduction = (1 - (new_count / original_count)) * 100
    print(f"Original Rows: {original_count:,}")
    print(f"Filtered Rows: {new_count:,}")
    print(f"Data Reduced by: {reduction:.2f}%")
    df = df_filtered
# -----------------------------------------------------------------


    from pyspark.sql.functions import col, count, desc

# 1. Get the top 500 Tail_Numbers by count
# Group, count, sort descending, and take the top 200
    top_tails_rows = (df.groupBy("Tail_Number")
                  .count()
                  .orderBy(desc("count"))
                  .limit(500)
                  .collect())

    # 2. Extract just the Tail_Number strings into a Python list
    top_tails_list = [row['Tail_Number'] for row in top_tails_rows]


    # 3. Filter the original DataFrame
    filtered_df = df.filter(col("Tail_Number").isin(top_tails_list))
    df = filtered_df
#------------------------------------------------------------------------
    from pyspark.sql import Window
    from pyspark.sql import functions as F

    # 1. Aggregate: Get Count, Sum, and Avg all at once
    daily_block_stats = df.groupBy(
        "Year",
        "Month",
        "DayofMonth",
        "OriginAirportID",
        "DepTimeBlk"
    ).agg(
        F.count("*").alias("Block_Flight_Count"),              # Volume
        F.sum("DepDelayMinutes").alias("Block_Total_Delay"),   # Backlog/Load
        F.avg("DepDelayMinutes").alias("Block_Avg_Delay")      # Intensity
    )

    # 2. Define Window (Same as before)
    window_spec = Window.partitionBy(
        "Year", "Month", "DayofMonth", "OriginAirportID"
    ).orderBy("DepTimeBlk")

    # 3. Lag all metrics to get the "Previous Block's" stats
    # We look back 1 block to see what situation the current flight is walking into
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

    # 4. Cleanup and Select
    # We only need the key columns and the new "Prior" features
    feature_df = feature_df.select(
        "Year", "Month", "DayofMonth", "OriginAirportID", "DepTimeBlk",
        "Prior_Block_Count",
        "Prior_Block_Total_Delay",
        "Prior_Block_Avg_Delay"
    ).na.fill(0) # Safety fill for nulls

    # 5. Join back
    df = df.join(
        feature_df,
        on=["Year", "Month", "DayofMonth", "OriginAirportID", "DepTimeBlk"],
        how="left"
    )


#-----------------------------------------------------------------------
    from pyspark.sql.functions import col, when, lit

    # 1. Define your Feature Groups
    # Note: I removed duplicates (Month, DayOfWeek, etc) from tail_cols because they are already in cat_cols
    cat_cols = [
        'Month', 'Quarter', 'DepTimeBlk', 'ArrTimeBlk', 'City', 'DayofMonth',
        'DayOfWeek', 'DOT_ID_Operating_Airline', 'OriginAirportID', 'DestAirportID',
        'DistanceGroup', 'ppt_label', 'tavg_label', 'IsUSHoliday', 'FrioExtremo','Tail_Number' 
    ]

    num_cols = ['ppt', 'tavg', 'Distance', 'Prior_Block_Avg_Delay']

    # Specific Tail/Registry columns we want to ADD
    tail_spec_cols = ['YEAR MFR', 'MFR MDL CODE', 'ENG MFR MDL', 'TYPE ENGINE']

    # We need 'Year' for calculation, even if it's not a final feature
    required_cols = list(set(cat_cols + num_cols + tail_spec_cols + ['Year', label_col]))

    # 2. Select & Clean
    # We select the unique list of columns first
    df_model = df.select(*required_cols).na.drop()


# Calculate Aircraft Age
    # We use 'try_cast' (via expr) to safely handle the whitespace strings like "    "
    # If casting fails, it returns NULL, and the subtraction result becomes NULL.
    # We then coalesce any NULL results to 0.
    df_model = df_model.withColumn(
        "Aircraft_Age",
        F.coalesce(
            col("Year") - F.expr("try_cast(trim(`YEAR MFR`) as int)"), 
            lit(0)
        )
    )

    # Cast Registry Codes to String for Indexing
    df_model = df_model.withColumn("MFR_MDL_CODE", col("MFR MDL CODE").cast("string")) \
                       .withColumn("ENG_MFR_MDL", col("ENG MFR MDL").cast("string")) \
                       .withColumn("TYPE ENGINE", col("TYPE ENGINE").cast("string"))

    # Drop helper columns
    df = df_model.drop("YEAR MFR", "Year")
    #SAVE  DATASET
    df.write.mode("overwrite").parquet("datasets/FlighData_Gold")
    # Cache before training
    df.cache()
    print("-------count df--")
    print(df.count())
    df.printSchema()
     # --- Sample data for faster experimentation ---
    #df=df.sample(0.01,seed=42)
    categorical_cols=['Month' , 'Quarter', 'DepTimeBlk', 'ArrTimeBlk', 'City', 'DayofMonth','DayOfWeek', 'DOT_ID_Operating_Airline', 'OriginAirportID', 'DestAirportID','DistanceGroup', 'ppt_label', 'tavg_label', 'IsUSHoliday', 'FrioExtremo',"TYPE ENGINE","ENG_MFR_MDL","MFR_MDL_CODE","Aircraft_Age"]
    numerical_cols = ['ppt' , 'tavg', 'Distance', 'Prior_Block_Avg_Delay'] 
    # --- Run multiple model configurations ---
    # Run 1: CatBoost

    categorical_cols_run1 = ['DOT_ID_Operating_Airline', 'DepTimeBlk', 'ArrTimeBlk', 'Month', 'City', 'DayOfWeek', 'Quarter', 'DestAirportID', 'ppt_label', 'tavg_label', 'OriginAirportID']
    numerical_cols_run1 = []
#    run_catboost(categorical_cols, numerical_cols, label_col, df)


    # Run 2: XGBoost

    categorical_cols_run2 = ['DepTimeBlk', 'Quarter', 'DOT_ID_Operating_Airline', 'ArrTimeBlk', 'Month', 'DayOfWeek', 'FrioExtremo',  'IsUSHoliday','DayofMonth','DistanceGroup','ppt_label']
    numerical_cols_run2 =  []

#    run_xgboost(categorical_cols, numerical_cols, label_col, df)


    # Run 3: Gradient Boosting
    categorical_cols_run3 = ['DepTimeBlk', 'Month',
                             'DayofMonth',  'ArrTimeBlk', 'DayOfWeek','OriginAirportID','DestAirportID', 'DOT_ID_Operating_Airline',"MFR_MDL_CODE", "TYPE ENGINE","Tail_Number"]
    numerical_cols_run3 = ['Prior_Block_Avg_Delay','Distance','Aircraft_Age']
#    run_gradient_boost(categorical_cols, numerical_cols, label_col, df)

    # Run 4: Random Forest
    categorical_cols_run4 = ['ArrTimeBlk', 'DOT_ID_Operating_Airline', 'DepTimeBlk', 'Month',
                             'OriginAirportID', 'City', 'DayOfWeek']
    numerical_cols_run4 = []
    #run_random_forest(categorical_cols, numerical_cols, label_col, df)



    spark.stop()



if __name__ == "__main__": main()
