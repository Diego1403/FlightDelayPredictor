from data.gold import silver_to_gold


def _silver_row(**over):
    base = {
        "Year": 2023, "Month": 1, "Quarter": 1, "DayofMonth": 15, "DayOfWeek": 7,
        "FlightDate": 20230115, "DepTimeBlk": "0800-0859", "ArrTimeBlk": "1000-1059",
        "City": "Albuquerque", "DOT_ID_Operating_Airline": 20304,
        "OriginAirportID": 10140, "DestAirportID": 11292, "DistanceGroup": 2,
        "Distance": 500, "Tail_Number": "N1", "DepDelayMinutes": 0,
        "DepDel15": 0, "tavg": 20, "ppt": 5, "ppt_label": 2, "tavg_label": 5,
        "FrioExtremo": 0, "IsUSHoliday": 0,
    }
    base.update(over)
    return base


def test_silver_to_gold_builds_model_columns(spark, tmp_path):
    # Two tail numbers so filtering keeps at least one; single airport pair.
    rows = [_silver_row(Tail_Number="N1"), _silver_row(Tail_Number="N1", DayofMonth=16)]
    silver = spark.createDataFrame([tuple(r.values()) for r in rows], list(rows[0].keys()))

    # Minimal tail-number lookup CSV (N-NUMBER without the leading N).
    import os
    tail_path = os.path.join(str(tmp_path), "tails.csv")
    with open(tail_path, "w", newline="") as f:
        f.write("N-NUMBER,YEAR MFR,MFR MDL CODE,ENG MFR MDL,TYPE ENGINE\n")
        f.write("1,2010,ABC,ENG1,5\n")

    gold = silver_to_gold(silver, spark, tail_path, max_airports=64, max_tail_numbers=500)
    cols = set(gold.columns)
    for expected in ["DepDel15", "Aircraft_Age", "Prior_Block_Avg_Delay",
                     "TYPE ENGINE", "Year", "City", "tavg"]:
        assert expected in cols
    assert gold.count() >= 1
