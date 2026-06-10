from data.bronze import FLIGHT_SCHEMA
from data.silver import bronze_to_silver_flight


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
