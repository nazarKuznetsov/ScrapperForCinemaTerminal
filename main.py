import logging
import os

from dotenv import load_dotenv

from src.extractors import (
    RottenTomatoesScraper,
    TheNumbersScraper,
    WikipediaCinemaScoreScraper,
)
from src.loaders.supabase_client import SupabaseClient


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
    )


def main() -> None:
    load_dotenv()
    configure_logging()
    logger = logging.getLogger("pipeline")
    scraper = TheNumbersScraper()
    rt_scraper = RottenTomatoesScraper()
    wiki_cs_scraper = WikipediaCinemaScoreScraper()

    try:
        max_pages = int(os.getenv("THE_NUMBERS_MAX_PAGES", "2"))
        base_url = os.getenv(
            "THE_NUMBERS_BUDGETS_URL",
            "https://web.archive.org/web/20240101000000/https://www.the-numbers.com/movie/budgets/all",
        )
        logger.info("Starting extract from The Numbers: %s", base_url)
        budgets_df = scraper.fetch_budgets(base_url=base_url, max_pages=max_pages)

        logger.info("Starting enrichment with daily grosses.")
        final_df = scraper.enrich_with_daily_gross(budgets_df)

        logger.info("Starting enrichment with Rotten Tomatoes audience scores.")
        final_df = rt_scraper.enrich_with_rt_scores(final_df)

        logger.info("Starting enrichment with Wikipedia CinemaScore grades.")
        final_df = wiki_cs_scraper.enrich_with_cinemascores(final_df)

        logger.info("Rows prepared for upload: %s", len(final_df))
        logger.info("Deduplicating rows before upload...")
        final_df = final_df.drop_duplicates(subset=["title", "release_date"], keep="last")

        supabase_client = SupabaseClient()
        upserted_rows = supabase_client.upsert_movies(final_df)
        logger.info("Pipeline completed successfully. Upserted rows: %s", upserted_rows)
    except Exception as exc:
        logger.error("Pipeline execution failed: %s", exc)
        raise
    finally:
        scraper.close()
        rt_scraper.close()
        wiki_cs_scraper.close()


if __name__ == "__main__":
    main()
