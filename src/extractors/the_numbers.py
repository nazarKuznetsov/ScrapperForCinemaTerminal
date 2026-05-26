from __future__ import annotations

import re
from io import StringIO

import pandas as pd
from bs4 import BeautifulSoup
from requests import Response

from src.extractors.base_scraper import BaseScraper
from src.transformers.cleaner import MovieDataCleaner, categorize_budget


class TheNumbersScraper(BaseScraper):
    OFFSET_STEP = 100
    FIRST_OFFSET = 1
    TARGET_COLUMNS = [
        "title",
        "release_date",
        "budget_tier",
        "domestic_gross",
        "worldwide_gross",
        "thursday_preview",
        "true_friday",
        "friday_gross",
        "saturday_gross",
        "sunday_gross",
        "opening_weekend_total",
        "rt_audience",
        "cinemascore",
        "cs_val",
        "is_long_weekend",
    ]
    SCHEMA_PLACEHOLDERS = [
        "thursday_preview",
        "true_friday",
        "friday_gross",
        "saturday_gross",
        "sunday_gross",
        "opening_weekend_total",
        "rt_audience",
        "cinemascore",
        "cs_val",
        "is_long_weekend",
    ]

    def __init__(
        self,
        timeout: int = 20,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
    ) -> None:
        super().__init__(
            timeout=timeout,
            max_retries=max_retries,
            backoff_factor=backoff_factor,
        )
        self.cleaner = MovieDataCleaner(
            currency_columns=[
                "production_budget",
                "domestic_gross",
                "worldwide_gross",
                "thursday_preview",
                "friday_gross",
                "saturday_gross",
                "sunday_gross",
                "opening_weekend_total",
            ],
            date_columns=["release_date"],
        )

    def parse(self, response: Response) -> pd.DataFrame:
        try:
            soup = BeautifulSoup(response.text, "html.parser")
            html_tables = soup.find_all("table")
            if not html_tables:
                self.logger.error("No HTML tables found on page: %s", response.url)
                return pd.DataFrame()

            parsed_tables = []
            for table in html_tables:
                parsed_tables.extend(pd.read_html(StringIO(str(table))))

            return self._select_budget_table(parsed_tables)
        except Exception as exc:
            self.logger.error("Unable to parse tables from page %s: %s", response.url, exc)
            return pd.DataFrame()

    def fetch_budgets(self, base_url: str, max_pages: int = 1) -> pd.DataFrame:
        if max_pages < 1:
            raise ValueError("max_pages must be greater than or equal to 1.")

        self.logger.info(
            "Starting The Numbers parsing. base_url=%s, max_pages=%s",
            base_url,
            max_pages,
        )

        raw_tables = []
        processed_pages = 0

        for page_index in range(max_pages):
            page_url = self._build_page_url(base_url=base_url, page_index=page_index)
            response = self.get(page_url)
            if response is None:
                continue

            page_df = self.parse(response)
            if page_df.empty:
                self.logger.error("No budget table parsed for page: %s", page_url)
                continue

            raw_tables.append(page_df)
            processed_pages += 1

        self.logger.info("Processed pages: %s", processed_pages)

        if not raw_tables:
            self.logger.error("No data collected from The Numbers. Returning empty DataFrame.")
            return pd.DataFrame()

        concatenated_df = pd.concat(raw_tables, ignore_index=True)
        self.logger.info("Rows after concatenation: %s", len(concatenated_df))
        return self._transform_data(concatenated_df)

    def _build_page_url(self, base_url: str, page_index: int) -> str:
        if page_index == 0:
            return base_url.rstrip("/")

        stripped_url = base_url.rstrip("/")
        match = re.search(r"/(\d+)$", stripped_url)
        if match:
            start_offset = int(match.group(1))
            next_offset = start_offset + (self.OFFSET_STEP * page_index)
            return re.sub(r"/\d+$", f"/{next_offset}", stripped_url)

        next_offset = self.FIRST_OFFSET + (self.OFFSET_STEP * page_index)
        return f"{stripped_url}/{next_offset}"

    def _select_budget_table(self, tables: list[pd.DataFrame]) -> pd.DataFrame:
        if not tables:
            return pd.DataFrame()

        required_columns = {"releasedate", "movie", "productionbudget"}

        for table in tables:
            normalized = self._normalize_columns(table)
            normalized_column_set = set(
                normalized.columns.str.replace(" ", "", regex=False).str.lower()
            )
            if required_columns.issubset(normalized_column_set):
                return normalized

        return self._normalize_columns(max(tables, key=len))

    def _normalize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        normalized = df.copy()

        if isinstance(normalized.columns, pd.MultiIndex):
            normalized.columns = normalized.columns.map(
                lambda col: " ".join(
                    [str(part) for part in col if str(part).lower() != "nan"]
                ).strip()
            )
        else:
            normalized.columns = normalized.columns.astype(str)

        normalized.columns = (
            normalized.columns.str.replace("\xa0", " ", regex=False)
            .str.strip()
            .str.replace(r"\s+", " ", regex=True)
        )
        return normalized

    def _transform_data(self, df: pd.DataFrame) -> pd.DataFrame:
        transformed = self._normalize_columns(df)
        transformed = transformed.rename(
            columns={
                "Release Date": "release_date",
                "ReleaseDate": "release_date",
                "Movie": "title",
                "Production Budget": "production_budget",
                "ProductionBudget": "production_budget",
                "Domestic Gross": "domestic_gross",
                "DomesticGross": "domestic_gross",
                "Worldwide Gross": "worldwide_gross",
                "WorldwideGross": "worldwide_gross",
                "Worldwide": "worldwide_gross",
            }
        )

        source_columns = [
            "title",
            "release_date",
            "production_budget",
            "domestic_gross",
            "worldwide_gross",
        ]
        transformed = transformed.loc[:, transformed.columns.intersection(source_columns)]
        transformed = transformed.reindex(columns=source_columns + self.SCHEMA_PLACEHOLDERS)
        transformed = self.cleaner.clean(transformed)
        transformed = categorize_budget(transformed, "production_budget")

        if "production_budget" in transformed.columns:
            transformed = transformed.drop(columns=["production_budget"])

        transformed = transformed.reindex(columns=self.TARGET_COLUMNS)
        transformed.loc[:, ["title", "budget_tier", "cinemascore"]] = transformed.loc[
            :, ["title", "budget_tier", "cinemascore"]
        ].apply(lambda col: col.astype("string"))
        transformed.loc[:, "release_date"] = pd.to_datetime(
            transformed.loc[:, "release_date"], errors="coerce"
        )
        return transformed
