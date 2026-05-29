import logging
import pandas as pd
from src.extractors.rotten_tomatoes import RottenTomatoesScraper

# Настраиваем логирование, чтобы видеть прогресс
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s",
)

def test_rt_parsing():
    # Создаем фейковый мини-датафрейм для проверки
    dummy_data = {
        "title": [
            "Avatar: The Way of Water", # Спецсимволы и двоеточие
            "Spider-Man 2",             # Дефис и цифра
            "The Avengers"              # Популярное название, может требовать год
        ],
        "release_date": pd.to_datetime(["2022-12-09", "2004-07-02", "2012-05-04"])
    }
    df = pd.DataFrame(dummy_data)
    
    scraper = RottenTomatoesScraper()
    print("--- Starting RT Test ---")
    
    try:
        # Запускаем обогащение
        result_df = scraper.enrich_with_rt_scores(df)
        print("\n--- Test Results ---")
        print(result_df[["title", "rt_audience"]])
    except Exception as e:
        print(f"Error during testing: {e}")
    finally:
        scraper.close()

if __name__ == "__main__":
    test_rt_parsing()