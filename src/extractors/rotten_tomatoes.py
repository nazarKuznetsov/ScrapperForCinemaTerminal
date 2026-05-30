from __future__ import annotations

import asyncio
import re
from typing import Any

import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi.requests import Response

from src.extractors.base_scraper import BaseScraper

class RottenTomatoesScraper(BaseScraper):
    BASE_RT_URL = "https://www.rottentomatoes.com/m"

    def parse(self, response: Response) -> int | pd._libs.missing.NAType:
        return self._parse_audience_score(response.text)

    def _generate_rt_urls(self, title: str, release_date: pd.Timestamp) -> list[str]:
        base_title = str(title).replace("-", " ")
        normalized_title = re.sub(r"[^\w\s]", "", base_title.lower())
        year = release_date.year if pd.notna(release_date) else None
        normalized_title = re.sub(r"\s+", " ", normalized_title).strip()

        tokens = [token for token in normalized_title.split(" ") if token]
        slug_standard = "_".join(tokens)
        slug_compact = "".join(tokens)

        slug_candidates = [slug_standard, slug_compact]

        if len(tokens) >= 2 and tokens[-1].isdigit():
            token_tail_variant = f"{''.join(tokens[:-1])}_{tokens[-1]}"
            slug_candidates.append(token_tail_variant)

        article_tokens = [token for token in tokens if token not in {"the", "a", "an"}]
        if article_tokens:
            slug_candidates.append("_".join(article_tokens))
            slug_candidates.append("".join(article_tokens))

        slug_candidates = [slug for slug in slug_candidates if slug]
        unique_urls: list[str] = []
        for slug in slug_candidates:
            if not slug:
                continue

            base_url = f"{self.BASE_RT_URL}/{slug}"
            if base_url not in unique_urls:
                unique_urls.append(base_url)

            if year is not None:
                year_url = f"{self.BASE_RT_URL}/{slug}_{year}"
                if year_url not in unique_urls:
                    unique_urls.append(year_url)

        return unique_urls

    def _extract_score_value(self, raw_value: str | None) -> int | pd._libs.missing.NAType:
        if raw_value is None:
            return pd.NA

        match = re.search(r"(\d{1,3})", str(raw_value))
        if match is None:
            return pd.NA

        score = int(match.group(1))
        if 0 <= score <= 100:
            return score
        return pd.NA

    def _parse_audience_score(self, html: str) -> int | pd._libs.missing.NAType:
        regex_patterns = [
            r'"audience(?:Score|All)"\s*:\s*\{[\s\S]{0,500}?"score"\s*:\s*"?(\d{1,3})',
            r'"score"\s*:\s*"?(\d{1,3})[\s\S]{0,200}?"audience(?:Score|All)"',
        ]
        for pattern in regex_patterns:
            match = re.search(pattern, html)
            if match is None:
                continue
            regex_score = self._extract_score_value(match.group(1))
            if pd.notna(regex_score):
                return regex_score

        soup = BeautifulSoup(html, "html.parser")

        scoreboard_tags = soup.find_all(["score-board", "score-board-deprecated"])
        for scoreboard_tag in scoreboard_tags:
            scoreboard_score = self._extract_score_value(scoreboard_tag.get("audiencescore"))
            if pd.notna(scoreboard_score):
                return scoreboard_score

        slot_tags = soup.find_all(attrs={"slot": "audienceScore"})
        for slot_tag in slot_tags:
            slot_score = self._extract_score_value(slot_tag.get_text(" ", strip=True))
            if pd.notna(slot_score):
                return slot_score

        audience_score_tags = soup.find_all(attrs={"data-qa": "audience-score"})
        for tag in audience_score_tags:
            tag_score = self._extract_score_value(tag.get_text(" ", strip=True))
            if pd.notna(tag_score):
                return tag_score

        return pd.NA

    async def _fetch_single_movie_rt_score(
        self,
        row: dict[str, Any],
        semaphore: asyncio.Semaphore,
    ) -> dict[str, Any]:
        async with semaphore:
            title = row.get("title")
            raw_release_date = row.get("release_date")
            release_date = pd.to_datetime(raw_release_date, errors="coerce")
            candidate_urls = self._generate_rt_urls(title=title, release_date=release_date)

            audience_score: int | pd._libs.missing.NAType = pd.NA
            for candidate_url in candidate_urls:
                response = await self.get_async(candidate_url)
                if response is None or response.status_code != 200:
                    continue

                parsed_score = self.parse(response)
                if pd.notna(parsed_score):
                    audience_score = parsed_score
                    break

            return {
                "title": title,
                "release_date": raw_release_date,
                "rt_audience": audience_score,
            }

    async def _process_all_movies(self, unique_movies: pd.DataFrame) -> list[dict[str, Any]]:
        semaphore = asyncio.Semaphore(15)
        movie_records = unique_movies.to_dict(orient="records")
        tasks = [
            self._fetch_single_movie_rt_score(row=movie_row, semaphore=semaphore)
            for movie_row in movie_records
        ]
        score_records = await asyncio.gather(*tasks)
        self.logger.info("Finished fetching RT scores.")
        return score_records

    def enrich_with_rt_scores(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.logger.info("Input DataFrame is empty. Skipping RT enrichment.")
            return df.copy()

        enriched = df.copy()
        if "rt_audience" not in enriched.columns:
            enriched["rt_audience"] = pd.Series(pd.NA, index=enriched.index, dtype="Int64")

        required_columns = ["title", "release_date"]
        if not set(required_columns).issubset(enriched.columns):
            self.logger.info("Columns %s are required for RT enrichment.", required_columns)
            enriched["rt_audience"] = pd.to_numeric(enriched["rt_audience"], errors="coerce").astype(
                "Int64"
            )
            return enriched

        unique_movies = enriched.loc[:, required_columns].drop_duplicates().reset_index(drop=True)
        score_records = asyncio.run(self._process_all_movies(unique_movies))

        scores_df = pd.DataFrame(score_records)
        merged = enriched.merge(scores_df, on=["title", "release_date"], how="left", suffixes=("", "_rt"))

        if "rt_audience_rt" in merged.columns:
            merged["rt_audience"] = merged["rt_audience_rt"].combine_first(merged["rt_audience"])
            merged = merged.drop(columns=["rt_audience_rt"])

        merged["rt_audience"] = (
            pd.to_numeric(merged["rt_audience"], errors="coerce")
            .clip(lower=0, upper=100)
            .round()
            .astype("Int64")
        )
        return merged
