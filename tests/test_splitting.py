from data.splitting import temporal_split


def _make_df(spark):
    rows = [(2023, m, d) for m in range(1, 13) for d in (1, 15)]
    return spark.createDataFrame(rows, ["Year", "Month", "DayofMonth"])


def _date_keys(sdf):
    return [r.Year * 10000 + r.Month * 100 + r.DayofMonth for r in sdf.collect()]


def test_split_is_chronological(spark):
    train, val, test = temporal_split(_make_df(spark), train_frac=0.6, val_frac=0.2)
    assert max(_date_keys(train)) <= min(_date_keys(val))
    assert max(_date_keys(val)) <= min(_date_keys(test))


def test_split_partitions_all_rows(spark):
    df = _make_df(spark)
    train, val, test = temporal_split(df)
    assert train.count() + val.count() + test.count() == df.count()
    assert train.count() > 0 and val.count() > 0 and test.count() > 0


def test_split_does_not_leak_helper_column(spark):
    train, val, test = temporal_split(_make_df(spark))
    for part in (train, val, test):
        assert "Date_Key" not in part.columns
