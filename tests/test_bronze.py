import os

from data.bronze import (
    load_bronze_flight, load_bronze_weather,
    load_bronze_city_market_lut, load_bronze_uscities,
)


def _write(path, text):
    with open(path, "w", newline="") as f:
        f.write(text)


def test_load_bronze_flight_applies_schema_and_date(spark, tmp_path):
    raw = str(tmp_path)
    # Header uses BTS "Reporting" names; schema renames positionally to "Operating".
    header = ("Year,Quarter,Month,DayofMonth,DayOfWeek,FlightDate,"
              "DOT_ID_Reporting_Airline,Tail_Number,Flight_Number_Reporting_Airline,"
              "OriginAirportID,OriginCityMarketID,DestAirportID,DestCityMarketID,"
              "CRSDepTime,DepDelayMinutes,DepDel15,DepartureDelayGroups,DepTimeBlk,"
              "CRSArrTime,ArrDelayMinutes,ArrDel15,ArrivalDelayGroups,ArrTimeBlk,"
              "Cancelled,CancellationCode,CRSElapsedTime,ActualElapsedTime,Distance,"
              "DistanceGroup,CarrierDelay,WeatherDelay,NASDelay,SecurityDelay,LateAircraftDelay")
    row = ("2023,1,1,15,7,2023-01-15,20304,N1,100,10140,30001,11292,30002,"
           "0800,5.0,0,0,0800-0859,1000,3.0,0,0,1000-1059,0.0,,120.0,118.0,500,"
           "2,0.0,0.0,0.0,,")
    _write(os.path.join(raw, "2023.csv"), header + "\n" + row + "\n")

    df = load_bronze_flight(spark, raw, years=[2023])
    assert df.count() == 1
    r = df.collect()[0]
    assert r["DOT_ID_Operating_Airline"] == "20304"  # renamed by schema
    assert str(r["FlightDate"]) == "2023-01-15"       # converted to date


def test_load_bronze_city_market_lut_extracts_city_state(spark, tmp_path):
    raw = str(tmp_path)
    os.makedirs(os.path.join(raw, "LookUpTable"))
    _write(os.path.join(raw, "LookUpTable", "L_CITY_MARKET_ID.csv"),
           'Code,Description\n30001,"Albuquerque, NM"\n99999,"NoState"\n')
    df = load_bronze_city_market_lut(spark, raw)
    rows = {r["Code"]: (r["City"], r["State"]) for r in df.collect()}
    assert rows == {30001: ("Albuquerque", "NM")}  # NoState row dropped


def test_load_bronze_uscities_selects_city_fips(spark, tmp_path):
    raw = str(tmp_path)
    _write(os.path.join(raw, "uscities.csv"),
           "city,county_fips,other\nAlbuquerque,35001,z\n")
    df = load_bronze_uscities(spark, raw)
    assert set(df.columns) == {"city", "county_fips"}
    assert df.collect()[0]["county_fips"] == 35001


def test_load_bronze_weather_applies_schema(spark, tmp_path):
    raw = str(tmp_path)
    _write(os.path.join(raw, "weater_data.csv"),
           "st_abb,st_code,county_name,fips,date,stability,tavg,ppt\n"
           "NM,35,Bernalillo,35001,20230115,stable,20.4,5.2\n")
    df = load_bronze_weather(spark, raw)
    r = df.collect()[0]
    assert r["fips"] == 35001 and r["tavg"] == 20.4
