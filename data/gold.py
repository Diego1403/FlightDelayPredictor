import logging

from data.enrichment import enrich_with_aircraft_data
from data.filtering import filter_top_airports, filter_top_tail_numbers
from data.features import add_prior_block_features, get_model_dataframe

logger = logging.getLogger(__name__)


def silver_to_gold(silver_df, spark, tail_numbers_path, max_airports=64, max_tail_numbers=500):
    """Turn the joined silver table into the model-ready gold table:
    aircraft enrichment -> top airport/tail filtering -> prior-block lag
    features -> final model column selection (Year retained for splitting)."""
    df = enrich_with_aircraft_data(silver_df, spark, tail_numbers_path)
    df = filter_top_airports(df, n=max_airports)
    df = filter_top_tail_numbers(df, n=max_tail_numbers)
    df = add_prior_block_features(df)
    return get_model_dataframe(df)
