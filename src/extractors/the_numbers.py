from __future__ import annotations

import re
from io import StringIO
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup, Tag
from requests import Response

from src.extractors.base_scraper import BaseScraper
from src.transformers.cleaner import (
    MovieDataCleaner,
    apply_qa_filters,
    calculate_true_friday,
    categorize_budget,
)


class TheNumbersScraper(BaseScraper):
    OFFSET_STEP = 100
    FIRST_OFFSET = 1
    BASE_SITE_URL = "https://www.the-numbers.com"
    TARGET_COLUMNS = [
        "title",
        "release_date",
        "genre",
        "budget_tier",
        "source_url",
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
        "genre",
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

        raw_tables: list[pd.DataFrame] = []
        processed_pages = 0

        for page_index in range(max_pages):
            page_url = self._build_page_url(base_url=base_url, page_index=page_index)
            response = self.get(page_url)
            if response is None:
                continue

            try:
                soup = BeautifulSoup(response.text, "html.parser")
                budget_table = self._find_budget_table(soup)
                if budget_table is None:
                    self.logger.error("Budget table not found for page: %s", page_url)
                    continue

                link_rows: list[dict[str, str]] = []
                for row in budget_table.find_all("tr"):
                    a_tag = row.find("a", href=True)
                    if a_tag is None:
                        continue
                    title = a_tag.get_text(" ", strip=True)
                    href = a_tag.get("href", "").strip()
                    if not title or not href:
                        continue
                    link_rows.append(
                        {
                            "title": title,
                            "source_url": urljoin(self.BASE_SITE_URL, href),
                        }
                    )

                df_links = pd.DataFrame(link_rows)
                if not df_links.empty:
                    df_links = (
                        df_links.assign(
                            title=df_links.loc[:, "title"]
                            .astype("string")
                            .str.strip()
                            .str.replace(r"\s+", " ", regex=True)
                        )
                        .drop_duplicates(subset=["title"], keep="first")
                        .reset_index(drop=True)
                    )

                df_data = pd.read_html(StringIO(str(budget_table)))[0]
                page_df = self._normalize_columns(df_data)
                if "Movie" in page_df.columns:
                    page_df.loc[:, "Movie"] = (
                        page_df.loc[:, "Movie"]
                        .astype("string")
                        .str.strip()
                        .str.replace(r"\s+", " ", regex=True)
                    )
                elif "Movie Name" in page_df.columns:
                    page_df = page_df.rename(columns={"Movie Name": "Movie"})
                    page_df.loc[:, "Movie"] = (
                        page_df.loc[:, "Movie"]
                        .astype("string")
                        .str.strip()
                        .str.replace(r"\s+", " ", regex=True)
                    )

                if not df_links.empty and "Movie" in page_df.columns:
                    page_df = page_df.rename(columns={"Movie": "title"})
                    page_df = pd.merge(page_df, df_links, on="title", how="left")
                elif "Movie" in page_df.columns:
                    page_df = page_df.rename(columns={"Movie": "title"})
                    page_df.loc[:, "source_url"] = pd.NA
                else:
                    page_df.loc[:, "source_url"] = pd.NA
            except Exception as exc:
                self.logger.error("Failed to parse page %s: %s", page_url, exc)
                continue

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

    def _find_budget_table(self, soup: BeautifulSoup) -> Tag | None:
        tables = soup.find_all("table")
        if not tables:
            return None

        required_columns = {"releasedate", "movie", "productionbudget"}
        for table in tables:
            header_values = pd.Index(
                [header.get_text(" ", strip=True) for header in table.find_all("th")]
            )
            normalized_header_set = set(
                header_values.str.replace("\xa0", " ", regex=False)
                .str.replace(r"\s+", " ", regex=True)
                .str.strip()
                .str.replace(" ", "", regex=False)
                .str.lower()
            )
            if required_columns.issubset(normalized_header_set):
                return table

        return tables[0]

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
                "Production Budget": "production_budget",
                "ProductionBudget": "production_budget",
            }
        )

        source_columns = [
            "title",
            "release_date",
            "production_budget",
            "source_url",
        ]
        transformed = transformed.loc[:, transformed.columns.intersection(source_columns)]
        transformed = transformed.reindex(columns=source_columns + self.SCHEMA_PLACEHOLDERS)
        transformed = self.cleaner.clean(transformed)
        transformed = categorize_budget(transformed, "production_budget")
        transformed = calculate_true_friday(transformed)
        transformed = apply_qa_filters(transformed)

        if "production_budget" in transformed.columns:
            transformed = transformed.drop(columns=["production_budget"])

        transformed = transformed.reindex(columns=self.TARGET_COLUMNS)
        transformed.loc[
            :, ["title", "genre", "budget_tier", "cinemascore", "source_url"]
        ] = transformed.loc[
            :, ["title", "genre", "budget_tier", "cinemascore", "source_url"]
        ].apply(lambda col: col.astype("string"))
        transformed.loc[:, "release_date"] = pd.to_datetime(
            transformed.loc[:, "release_date"], errors="coerce"
        )
        return transformed
