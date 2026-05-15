import logging

from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

DATE_KEY_COL = "Date_Key"


def temporal_split(df, train_frac=0.6, val_frac=0.2):
    """Split chronologically: train on the earliest dates, test on the latest.

    Flight delays are a time series; a random split would let the model train
    on flights from the same days it is tested on. Returns (train, val, test)
    DataFrames without the helper date column.
    """
    keyed = df.withColumn(
        DATE_KEY_COL,
        F.col("Year").cast("int") * 10000
        + F.col("Month").cast("int") * 100
        + F.col("DayofMonth").cast("int"),
    )
    train_cut, val_cut, max_key = keyed.approxQuantile(
        DATE_KEY_COL, [train_frac, train_frac + val_frac, 1.0], 0.001
    )

    # On date-concentrated data the quantiles can collapse (train_cut == val_cut,
    # or val_cut == max_key), producing an empty validation or test partition that
    # would later crash a trainer (e.g. XGBoost's neg/pos weight divides by zero).
    # Fail fast here with a clear message instead.
    if not (train_cut < val_cut < max_key):
        raise ValueError(
            "temporal_split produced an empty partition: dates are too concentrated "
            f"for fractions train={train_frac}, val={val_frac} "
            f"(cutoffs train<= {train_cut:.0f}, val<= {val_cut:.0f}, max {max_key:.0f}). "
            "Use a wider date range or different fractions."
        )

    train = keyed.filter(F.col(DATE_KEY_COL) <= train_cut).drop(DATE_KEY_COL)
    val = keyed.filter(
        (F.col(DATE_KEY_COL) > train_cut) & (F.col(DATE_KEY_COL) <= val_cut)
    ).drop(DATE_KEY_COL)
    test = keyed.filter(F.col(DATE_KEY_COL) > val_cut).drop(DATE_KEY_COL)

    logger.info(f"Temporal split cutoffs: train <= {train_cut:.0f}, val <= {val_cut:.0f}")
    return train, val, test
