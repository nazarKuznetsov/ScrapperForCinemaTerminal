import logging
import pandas as pd
from src.extractors.cinemascore import CinemaScoreScraper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

def test_cs_parsing():
    dummy_data = {
        "title": [
            "Avatar: The Way of Water",
            "Spider-Man 2",
            "The Avengers"
        ],
        "release_date": pd.to_datetime(["2022-12-09", "2004-07-02", "2012-05-04"])
    }
    df = pd.DataFrame(dummy_data)
    
    scraper = CinemaScoreScraper()
    print("--- Starting CinemaScore Test ---")
    
    try:
        result_df = scraper.enrich_with_cinemascores(df)
        print("\n--- Test Results ---")
        print(result_df[["title", "cinemascore"]])
    except Exception as e:
        print(f"Error during testing: {e}")
    finally:
        scraper.close()

if __name__ == "__main__":
    test_cs_parsing()