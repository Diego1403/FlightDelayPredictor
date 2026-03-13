from data.filtering import filter_top_airports, filter_top_tail_numbers


def test_filter_top_airports(spark):
    data = [
        (1, 2, "T1"), (1, 2, "T2"), (1, 2, "T3"),
        (1, 3, "T1"), (1, 3, "T2"),
        (3, 4, "T1"),
    ]
    df = spark.createDataFrame(data, ["OriginAirportID", "DestAirportID", "Tail_Number"])
    result = filter_top_airports(df, n=1)
    assert result.count() > 0
    origins = [row["OriginAirportID"] for row in result.select("OriginAirportID").distinct().collect()]
    assert 1 in origins


def test_filter_top_tail_numbers(spark):
    data = [
        (1, "T1"), (1, "T1"), (1, "T1"),
        (1, "T2"), (1, "T2"),
        (1, "T3"),
    ]
    df = spark.createDataFrame(data, ["OriginAirportID", "Tail_Number"])
    result = filter_top_tail_numbers(df, n=2)
    tails = [row["Tail_Number"] for row in result.select("Tail_Number").distinct().collect()]
    assert "T1" in tails
    assert "T2" in tails
    assert "T3" not in tails
