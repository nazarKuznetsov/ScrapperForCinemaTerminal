import logging

import pandas as pd

from src.loaders.supabase_client import SupabaseClient
from src.transformers.cleaner import MovieDataCleaner


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )


def run_pipeline(raw_df: pd.DataFrame | None = None) -> None:
    logger = logging.getLogger("pipeline")
    if raw_df is None or raw_df.empty:
        logger.info("No input data received. Pipeline execution skipped.")
        return

    cleaner = MovieDataCleaner()
    cleaned_df = cleaner.clean(raw_df)

    supabase_client = SupabaseClient()
    inserted_rows = supabase_client.upsert_movies(cleaned_df)
    logger.info("Pipeline execution completed. Upserted rows: %s", inserted_rows)


if __name__ == "__main__":
    configure_logging()
    logging.getLogger("pipeline").info("ETL scaffold initialized.")
