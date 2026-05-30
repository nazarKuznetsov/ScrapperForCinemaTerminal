from __future__ import annotations

import asyncio
import hashlib
import re
from pathlib import Path
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi.requests import Response

from src.extractors.base_scraper import BaseScraper


CACHE_DIR = Path("data/wikipedia_cache")


class WikipediaCinemaScoreScraper(BaseScraper):
    BASE_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki"
    CINEMASCORE_PATTERN = re.compile(
        r'CinemaScore.{0,1000}?grade\s+of\s+["“]?([A-F][+-]?)["”]?',
        re.IGNORECASE | re.DOTALL,
    )
    VALID_SCORES = {"A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F"}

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
        CACHE_DIR.mkdir(parents=True, exist_ok=True)

    def parse(self, response: Response) -> str | None:
        return self._parse_cinemascore(response.text)

    def _build_wikipedia_urls(self, title: str, release_year: int | str) -> list[str]:
        slug = re.sub(r"\s+", "_", str(title).strip())
        if not slug:
            return []

        release_year_value = str(release_year).strip()
        urls = [
            f"{self.BASE_WIKIPEDIA_URL}/{slug}_({release_year_value}_film)",
            f"{self.BASE_WIKIPEDIA_URL}/{slug}_(film)",
            f"{self.BASE_WIKIPEDIA_URL}/{slug}",
        ]

        deduped_urls: list[str] = []
        for url in urls:
            if url not in deduped_urls:
                deduped_urls.append(url)
        return deduped_urls

    def _build_cache_file(self, url: str) -> Path:
        url_hash = hashlib.md5(url.encode("utf-8")).hexdigest()
        return CACHE_DIR / f"{url_hash}.html"

    def _parse_cinemascore(self, html_content: str) -> str | None:
        text = BeautifulSoup(html_content, "html.parser").get_text(" ", strip=True)
        match = self.CINEMASCORE_PATTERN.search(text)
        if match is None:
            return None

        score = match.group(1).upper()
        return score if score in self.VALID_SCORES else None

    async def fetch_cinemascore(
        self,
        title: str,
        release_year: int | str,
        semaphore: asyncio.Semaphore,
    ) -> str | None:
        html_content: str | None = None

        async with semaphore:
            for url in self._build_wikipedia_urls(title=title, release_year=release_year):
                cache_file = self._build_cache_file(url)

                if cache_file.exists():
                    html_content = cache_file.read_text(encoding="utf-8")
                else:
                    response = await self.get_async(url)
                    if response is None or response.status_code == 404:
                        continue
                    if response.status_code != 200:
                        continue

                    html_content = response.text
                    cache_file.write_text(html_content, encoding="utf-8")

                if html_content is not None:
                    break

        if html_content is None:
            return None

        return self._parse_cinemascore(html_content)

    def _extract_release_year(self, release_date: Any) -> int | None:
        parsed_date = pd.to_datetime(release_date, errors="coerce", format="mixed")
        if pd.isna(parsed_date):
            return None
        return int(parsed_date.year)

    async def _fetch_single_movie_cinemascore(
        self,
        row: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> dict[str, Any]:
        title = row.get("title")
        release_date = row.get("release_date")
        release_year = self._extract_release_year(release_date)

        score = None
        if isinstance(title, str) and release_year is not None:
            score = await self.fetch_cinemascore(
                title=title,
                release_year=release_year,
                semaphore=semaphore,
            )

        return {
            "title": title,
            "release_date": release_date,
            "cinemascore": score,
        }

    async def _process_all_movies(self, unique_movies: pd.DataFrame) -> list[dict[str, Any]]:
        semaphore = asyncio.Semaphore(10)
        movie_records = unique_movies.to_dict(orient="records")
        tasks = [
            self._fetch_single_movie_cinemascore(row=movie_row, semaphore=semaphore)
            for movie_row in movie_records
        ]
        score_records = await asyncio.gather(*tasks)
        self.logger.info("Finished fetching Wikipedia CinemaScore grades.")
        return score_records

    def enrich_with_cinemascores(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.logger.info("Input DataFrame is empty. Skipping Wikipedia CinemaScore enrichment.")
            return df.copy()

        enriched = df.copy()
        if "cinemascore" not in enriched.columns:
            enriched["cinemascore"] = pd.Series(pd.NA, index=enriched.index, dtype="string")

        required_columns = ["title", "release_date"]
        if not set(required_columns).issubset(enriched.columns):
            self.logger.info(
                "Columns %s are required for Wikipedia CinemaScore enrichment.",
                required_columns,
            )
            enriched["cinemascore"] = enriched["cinemascore"].astype("string")
            return enriched

        unique_movies = enriched.loc[:, required_columns].drop_duplicates().reset_index(drop=True)
        score_records = asyncio.run(self._process_all_movies(unique_movies))

        scores_df = pd.DataFrame(score_records)
        merged = enriched.merge(
            scores_df,
            on=["title", "release_date"],
            how="left",
            suffixes=("", "_wiki"),
        )

        if "cinemascore_wiki" in merged.columns:
            merged["cinemascore"] = merged["cinemascore_wiki"].combine_first(
                merged["cinemascore"]
            )
            merged = merged.drop(columns=["cinemascore_wiki"])

        merged["cinemascore"] = merged["cinemascore"].astype("string").str.strip().str.upper()
        return merged
