from data.bronze import FLIGHT_SCHEMA
from data.silver import bronze_to_silver_flight, silver_join_weather, _is_us_holiday


def _flight_row(**over):
    base = {
        "Year": 2023, "Quarter": 1, "Month": 1, "DayofMonth": 15, "DayOfWeek": 7,
        "FlightDate": "2023-01-15", "DOT_ID_Operating_Airline": "20304",
        "Tail_Number": "N1", "Flight_Number_Operating_Airline": "100",
        "OriginAirportID": 10140, "OriginCityMarketID": 30001, "DestAirportID": 11292,
        "DestCityMarketID": "30002", "CRSDepTime": "800", "DepDelayMinutes": 0.0,
        "DepDel15": "0", "DepartureDelayGroups": "0", "DepTimeBlk": "0800-0859",
        "CRSArrTime": "1000", "ArrDelayMinutes": 3.0, "ArrDel15": "0",
        "ArrivalDelayGroups": "0", "ArrTimeBlk": "1000-1059", "Cancelled": 0.0,
        "CancellationCode": None, "CRSElapsedTime": 120.0, "ActualElapsedTime": 118.0,
        "Distance": "500", "DistanceGroup": "2", "CarrierDelay": None,
        "WeatherDelay": None, "NASDelay": None, "SecurityDelay": "0",
        "LateAircraftDelay": "0",
    }
    base.update(over)
    return base


def test_cleaning_drops_cancelled_and_arrival_cols(spark):
    rows = [_flight_row(), _flight_row(Cancelled=1.0, CRSDepTime="900")]
    df = spark.createDataFrame([tuple(r.values()) for r in rows], schema=FLIGHT_SCHEMA)
    out = bronze_to_silver_flight(df)

    assert out.count() == 1  # cancelled row removed
    for dropped in ["ArrDelayMinutes", "ArrDel15", "ArrivalDelayGroups",
                    "CancellationCode", "Cancelled"]:
        assert dropped not in out.columns


def test_cleaning_fills_null_delay_when_no_departure_delay(spark):
    r = _flight_row(DepDelayMinutes=0.0, CarrierDelay=None, WeatherDelay=None,
                    NASDelay=None)
    df = spark.createDataFrame([tuple(r.values())], schema=FLIGHT_SCHEMA)
    out = bronze_to_silver_flight(df).collect()[0]
    assert out["CarrierDelay"] == 0
    assert out["WeatherDelay"] == 0
    assert out["NASDelay"] == 0


def test_is_us_holiday_helper():
    assert _is_us_holiday(20230101) == 1   # New Year's Day
    assert _is_us_holiday(20230103) == 0   # ordinary Tuesday
    assert _is_us_holiday(None) == 0


def test_silver_join_weather_full_chain(spark):
    import datetime
    flight_cols = ["Year", "Month", "DayofMonth", "OriginCityMarketID", "FlightDate",
                   "OriginAirportID", "DepDel15"]
    flight = spark.createDataFrame(
        [(2023, 1, 15, 30001, datetime.date(2023, 1, 15), 10140, 0)], flight_cols
    )
    weather = spark.createDataFrame(
        [("NM", 35, "Bernalillo", 35001, 20230115, "stable", 20.4, 5.2)],
        ["st_abb", "st_code", "county_name", "fips", "date", "stability", "tavg", "ppt"],
    )
    uscities = spark.createDataFrame([("Albuquerque", 35001)], ["city", "county_fips"])
    lut = spark.createDataFrame(
        [(30001, "Albuquerque, NM", "Albuquerque", "NM")],
        ["Code", "Description", "City", "State"],
    )

    out = silver_join_weather(flight, weather, uscities, lut)
    assert out.count() == 1
    r = out.collect()[0]
    assert r["City"] == "Albuquerque"
    assert r["tavg"] == 20 and r["ppt"] == 5       # rounded to int
    assert r["ppt_label"] == 2 and r["tavg_label"] == 5   # (v/5)+1
    assert r["FrioExtremo"] == 0                    # tavg 20 not < -5
    assert r["FlightDate"] == 20230115             # date -> int yyyyMMdd
    assert r["IsUSHoliday"] == 0                    # Jan 15 2023 not a federal holiday
