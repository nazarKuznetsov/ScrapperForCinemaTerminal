from __future__ import annotations

import asyncio
import random
import re
from io import StringIO
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup, Tag
from curl_cffi.requests import Response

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
    BASE_SITE_URL = "https://web.archive.org"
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
                parsed_tables.extend(pd.read_html(StringIO(str(table)), flavor="lxml"))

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
                    anchor_tags = row.find_all("a", href=True)
                    movie_anchor = next(
                        (
                            anchor
                            for anchor in anchor_tags
                            if "/movie/" in anchor.get("href", "")
                        ),
                        None,
                    )
                    if movie_anchor is None:
                        continue
                    title = movie_anchor.get_text(" ", strip=True)
                    href = movie_anchor.get("href", "").strip()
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

                df_data = pd.read_html(StringIO(str(budget_table)), flavor="lxml")[0]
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

    async def _fetch_movie_daily_gross(self, url: str) -> dict:
        result = {
            "source_url": url,
            "thursday_preview": pd.NA,
            "friday_gross": pd.NA,
            "saturday_gross": pd.NA,
            "sunday_gross": pd.NA,
            "opening_weekend_total": pd.NA,
        }

        if not isinstance(url, str) or not url.strip():
            return result

        full_url = urljoin(self.BASE_SITE_URL, url.strip())

        try:
            await asyncio.sleep(random.uniform(1, 3))
            response = await self.get_async(full_url)
            if response is None:
                return result

            soup = BeautifulSoup(response.text, "html.parser")
            tables = soup.find_all("table")
            if not tables:
                return result

            daily_table: Tag | None = None
            for table in tables:
                headers = pd.Index([th.get_text(" ", strip=True) for th in table.find_all("th")])
                if headers.empty:
                    continue
                normalized_headers = headers.str.replace(r"\s+", "", regex=True).str.lower()
                if normalized_headers.str.contains("date").any() and normalized_headers.str.contains(
                    "gross"
                ).any():
                    daily_table = table
                    break

            if daily_table is None:
                return result

            daily_df = pd.read_html(StringIO(str(daily_table)), flavor="lxml")[0]
            daily_df = self._normalize_columns(daily_df)
            column_index = pd.Index(daily_df.columns.astype(str))
            normalized_columns = column_index.str.replace(r"\s+", "", regex=True).str.lower()

            date_candidates = column_index[normalized_columns.str.contains("date")]
            gross_candidates = column_index[normalized_columns.str.contains("gross")]
            if len(date_candidates) == 0 or len(gross_candidates) == 0:
                return result

            normalized_daily_df = daily_df.loc[:, [date_candidates[0], gross_candidates[0]]].copy()
            normalized_daily_df.columns = ["date", "gross"]
            normalized_daily_df["date"] = pd.to_datetime(
                normalized_daily_df.loc[:, "date"], errors="coerce"
            )
            normalized_daily_df["gross"] = pd.to_numeric(
                normalized_daily_df.loc[:, "gross"]
                .astype("string")
                .replace({r"[$,]": "", r"\s+": ""}, regex=True)
                .replace("", pd.NA),
                errors="coerce",
            )
            normalized_daily_df = normalized_daily_df.dropna(subset=["date"]).sort_values(
                by="date", ascending=True
            )
            if normalized_daily_df.empty:
                return result

            first_days = normalized_daily_df.head(5).copy()
            first_days["weekday"] = first_days.loc[:, "date"].dt.day_name()

            weekday_map = {
                "Thursday": "thursday_preview",
                "Friday": "friday_gross",
                "Saturday": "saturday_gross",
                "Sunday": "sunday_gross",
            }
            for weekday, column_name in weekday_map.items():
                day_values = first_days.loc[first_days.loc[:, "weekday"] == weekday, "gross"]
                if not day_values.empty:
                    result[column_name] = day_values.iloc[0]

            weekend_values = pd.Series(
                [result["friday_gross"], result["saturday_gross"], result["sunday_gross"]],
                dtype="Float64",
            )
            if weekend_values.notna().any():
                result["opening_weekend_total"] = weekend_values.sum(min_count=1)

            return result
        except Exception as exc:
            self.logger.error("Failed to fetch Daily Box Office for %s: %s", full_url, exc)
            return result

    def enrich_with_daily_gross(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or "source_url" not in df.columns:
            self.logger.info("Input DataFrame has no source_url data for daily enrichment.")
            return df

        enriched = df.copy()
        unique_urls = (
            enriched.loc[:, "source_url"]
            .dropna()
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
            .dropna()
            .drop_duplicates()
            .tolist()
        )

        if not unique_urls:
            self.logger.info("No valid source_url values found for enrichment.")
            return enriched

        total_urls = len(unique_urls)
        self.logger.info(
            "Starting async daily gross enrichment for %s movies (concurrency=%s).",
            total_urls,
            10,
        )

        async def _collect_gross_records(urls: list[str]) -> list[dict]:
            semaphore = asyncio.Semaphore(10)

            async def _fetch_with_limit(index: int, source_url: str) -> dict:
                async with semaphore:
                    self.logger.info("Fetching data for %s/%s movies...", index, total_urls)
                    return await self._fetch_movie_daily_gross(source_url)

            tasks = [
                asyncio.create_task(_fetch_with_limit(index, source_url))
                for index, source_url in enumerate(urls, start=1)
            ]
            return await asyncio.gather(*tasks)

        gross_records = asyncio.run(_collect_gross_records(unique_urls))

        gross_df = pd.DataFrame(gross_records)
        if gross_df.empty:
            self.logger.info("Daily gross enrichment returned no rows.")
            return enriched

        gross_df = gross_df.drop_duplicates(subset=["source_url"], keep="last")
        enrich_columns = [
            "source_url",
            "thursday_preview",
            "friday_gross",
            "saturday_gross",
            "sunday_gross",
            "opening_weekend_total",
        ]
        gross_df = gross_df.reindex(columns=enrich_columns)

        merged_df = enriched.merge(gross_df, on="source_url", how="left", suffixes=("", "_daily"))

        updatable_columns = [
            "thursday_preview",
            "friday_gross",
            "saturday_gross",
            "sunday_gross",
            "opening_weekend_total",
        ]
        for column_name in updatable_columns:
            daily_column = f"{column_name}_daily"
            if daily_column in merged_df.columns:
                merged_df.loc[:, column_name] = merged_df.loc[:, daily_column].combine_first(
                    merged_df.loc[:, column_name]
                )
                merged_df = merged_df.drop(columns=[daily_column])

        merged_df = calculate_true_friday(merged_df)
        merged_df = apply_qa_filters(merged_df)

        return merged_df.reindex(columns=self.TARGET_COLUMNS)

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
        transformed[
            ["title", "genre", "budget_tier", "cinemascore", "source_url"]
        ] = transformed.loc[
            :, ["title", "genre", "budget_tier", "cinemascore", "source_url"]
        ].apply(lambda col: col.astype("string"))
        transformed["release_date"] = pd.to_datetime(
            transformed.loc[:, "release_date"], errors="coerce"
        )
        transformed["is_long_weekend"] = 0
        transformed["is_long_weekend"] = transformed["is_long_weekend"].astype(int)
        return transformed
