import logging

import pandas as pd

from data.features import get_feature_columns, get_model_dataframe


def test_returns_two_non_empty_lists():
    cat_cols, num_cols = get_feature_columns()
    assert isinstance(cat_cols, list)
    assert isinstance(num_cols, list)
    assert len(cat_cols) > 0
    assert len(num_cols) > 0


def test_no_duplicates():
    cat_cols, num_cols = get_feature_columns()
    assert len(cat_cols) == len(set(cat_cols))
    assert len(num_cols) == len(set(num_cols))


def test_expected_columns_present():
    cat_cols, num_cols = get_feature_columns()
    assert 'Month' in cat_cols
    assert 'Aircraft_Age' in cat_cols
    assert 'Distance' in num_cols
    assert 'Prior_Block_Avg_Delay' in num_cols


def test_label_and_tail_excluded():
    cat_cols, num_cols = get_feature_columns()
    all_cols = cat_cols + num_cols
    assert 'DepDel15' not in all_cols
    assert 'Tail_Number' not in all_cols


def _model_row(**overrides):
    base = {
        'Month': 1, 'Quarter': 1, 'DepTimeBlk': '0800-0859', 'ArrTimeBlk': '1000-1059',
        'City': 'X', 'DayofMonth': 1, 'DayOfWeek': 1, 'DOT_ID_Operating_Airline': 1,
        'OriginAirportID': 1, 'DestAirportID': 2, 'DistanceGroup': 1, 'ppt_label': 'low',
        'tavg_label': 'mild', 'IsUSHoliday': 0, 'FrioExtremo': 0,
        'Tail_Number': 'N1', 'ppt': 0.0, 'tavg': 15.0, 'Distance': 500.0,
        'Prior_Block_Avg_Delay': 2.0, 'YEAR MFR': '2010', 'MFR MDL CODE': 1,
        'ENG MFR MDL': 2, 'TYPE ENGINE': 3, 'Year': 2023, 'DepDel15': 0,
    }
    base.update(overrides)
    return base


def test_get_model_dataframe_logs_dropped_rows(spark, caplog):
    pdf = pd.DataFrame([_model_row(), _model_row(ppt=None)])
    df = spark.createDataFrame(pdf)
    with caplog.at_level(logging.INFO, logger="data.features"):
        result = get_model_dataframe(df)
    assert result.count() == 1
    assert any("Dropped 1" in record.message for record in caplog.records)


def test_get_model_dataframe_retains_year(spark):
    pdf = pd.DataFrame([_model_row()])
    df = spark.createDataFrame(pdf)
    result = get_model_dataframe(df)
    assert "Year" in result.columns      # needed by temporal_split
    assert "YEAR MFR" not in result.columns  # aircraft raw col still dropped
