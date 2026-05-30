from __future__ import annotations

import json
import re
from urllib.parse import urljoin

import pandas as pd
from bs4 import BeautifulSoup
from curl_cffi.requests import Response

from src.extractors.base_scraper import BaseScraper


class CinemaScoreScraper(BaseScraper):
    SEARCH_API_URL = "https://api.cinemascore.com/search"
    SEARCH_HTML_URL = "https://www.cinemascore.com/"
    BASE_SITE_URL = "https://www.cinemascore.com"
    VALID_SCORES = {"A+", "A", "A-", "B+", "B", "B-", "C+", "C", "C-", "D+", "D", "D-", "F"}
    SCORE_PATTERN = re.compile(r"\b(A\+|A-|A|B\+|B-|B|C\+|C-|C|D\+|D-|D|F)\b", re.IGNORECASE)
    YEAR_PATTERN = re.compile(r"(19\d{2}|20\d{2})")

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
        self._search_cache: dict[str, list[dict[str, object]]] = {}
        self._score_cache: dict[tuple[str, int | None], str | pd._libs.missing.NAType] = {}

    def parse(self, response: Response) -> str | pd._libs.missing.NAType:
        return self._parse_cinemascore_from_html(response.text)

    def _normalize_title(self, title: str) -> str:
        normalized = re.sub(r"[^\w\s]", " ", str(title).lower())
        return re.sub(r"\s+", " ", normalized).strip()

    def _extract_year_from_text(self, value: str | None) -> int | None:
        if value is None:
            return None

        match = self.YEAR_PATTERN.search(str(value))
        if match is None:
            return None
        return int(match.group(1))

    def _extract_release_year(self, release_date: object) -> int | None:
        if release_date is None or pd.isna(release_date):
            return None

        parsed_date = pd.to_datetime(release_date, errors="coerce")
        if pd.isna(parsed_date):
            return None
        return int(parsed_date.year)

    def _is_year_match(self, candidate_year: int | None, release_year: int | None) -> bool:
        if release_year is None or candidate_year is None:
            return True
        return abs(candidate_year - release_year) <= 1

    def _extract_score_value(self, raw_value: str | None) -> str | pd._libs.missing.NAType:
        if raw_value is None:
            return pd.NA

        text = str(raw_value).strip().upper()
        if not text:
            return pd.NA

        if text in self.VALID_SCORES:
            return text

        contextual_text = text
        if len(text) > 6 and "CINEMASCORE" not in text and "GRADE" not in text:
            match = re.search(r"(?<![A-Z0-9])(A\+|A-|B\+|B-|C\+|C-|D\+|D-|F)(?![A-Z0-9])", text)
            if match is None:
                return pd.NA
            contextual_text = match.group(1)

        match = self.SCORE_PATTERN.search(contextual_text)
        if match is None:
            return pd.NA

        grade = match.group(1).upper()
        return grade if grade in self.VALID_SCORES else pd.NA

    def _parse_cinemascore_from_html(self, html: str) -> str | pd._libs.missing.NAType:
        regex_patterns = [
            r'"cinemascore"\s*:\s*"?([ABCDF][+-]?)',
            r"cinemascore[^A-F]{0,20}([ABCDF][+-]?)",
            r"movie\s*grade[^A-F]{0,20}([ABCDF][+-]?)",
        ]
        for pattern in regex_patterns:
            match = re.search(pattern, html, flags=re.IGNORECASE)
            if match is None:
                continue
            score = self._extract_score_value(match.group(1))
            if pd.notna(score):
                return score

        soup = BeautifulSoup(html, "html.parser")
        selectors = [
            "[data-cinemascore]",
            "[data-score]",
            "[class*='cinemascore']",
            "[id*='cinemascore']",
        ]

        for selector in selectors:
            for tag in soup.select(selector):
                raw_parts = [tag.get_text(" ", strip=True)]
                for attr_key in ["data-cinemascore", "data-score", "class", "id"]:
                    attr_value = tag.get(attr_key)
                    if isinstance(attr_value, list):
                        raw_parts.extend([str(value) for value in attr_value])
                    elif attr_value is not None:
                        raw_parts.append(str(attr_value))

                score = self._extract_score_value(" ".join(raw_parts))
                if pd.notna(score):
                    return score

        return pd.NA

    def _extract_title_from_candidate(self, candidate: dict[str, object]) -> str | None:
        title_keys = ["title", "name", "movie", "movie_title", "post_title", "label", "text"]
        for key in title_keys:
            value = candidate.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
            if isinstance(value, dict):
                rendered = value.get("rendered")
                if isinstance(rendered, str) and rendered.strip():
                    return rendered.strip()
        return None

    def _extract_url_from_candidate(self, candidate: dict[str, object]) -> str | None:
        url_keys = ["url", "link", "permalink", "href"]
        for key in url_keys:
            value = candidate.get(key)
            if isinstance(value, str) and value.strip():
                return urljoin(self.BASE_SITE_URL, value.strip())
        return None

    def _extract_year_from_candidate(self, candidate: dict[str, object], title_hint: str | None = None) -> int | None:
        year_keys = ["year", "release_year", "releaseYear", "release_date", "releaseDate", "date"]
        for key in year_keys:
            year = self._extract_year_from_text(str(candidate.get(key)))
            if year is not None:
                return year

        title_year = self._extract_year_from_text(title_hint)
        if title_year is not None:
            return title_year

        description_keys = ["description", "summary", "excerpt"]
        for key in description_keys:
            value = candidate.get(key)
            if isinstance(value, str):
                description_year = self._extract_year_from_text(value)
                if description_year is not None:
                    return description_year
        return None

    def _extract_score_from_candidate(self, candidate: dict[str, object]) -> str | pd._libs.missing.NAType:
        score_keys = ["cinemascore", "cinema_score", "score", "grade", "rating"]
        for key in score_keys:
            value = candidate.get(key)
            if value is None:
                continue
            score = self._extract_score_value(str(value))
            if pd.notna(score):
                return score

        description = candidate.get("description")
        if isinstance(description, str):
            description_score = self._extract_score_value(description)
            if pd.notna(description_score):
                return description_score
        return pd.NA

    def _collect_candidate_dicts(self, payload: object) -> list[dict[str, object]]:
        collected: list[dict[str, object]] = []

        if isinstance(payload, dict):
            if any(
                key in payload
                for key in [
                    "title",
                    "name",
                    "movie",
                    "movie_title",
                    "post_title",
                    "cinemascore",
                    "grade",
                    "score",
                ]
            ):
                collected.append(payload)
            for value in payload.values():
                collected.extend(self._collect_candidate_dicts(value))
            return collected

        if isinstance(payload, list):
            for item in payload:
                collected.extend(self._collect_candidate_dicts(item))
            return collected

        return collected

    def _parse_api_candidates(self, payload: object) -> list[dict[str, object]]:
        raw_candidates = self._collect_candidate_dicts(payload)
        parsed_candidates: list[dict[str, object]] = []

        for candidate in raw_candidates:
            title = self._extract_title_from_candidate(candidate)
            if title is None:
                continue

            parsed_candidates.append(
                {
                    "title": title,
                    "year": self._extract_year_from_candidate(candidate, title_hint=title),
                    "cinemascore": self._extract_score_from_candidate(candidate),
                    "url": self._extract_url_from_candidate(candidate),
                }
            )

        unique_candidates: list[dict[str, object]] = []
        seen_keys: set[tuple[object, object, object, object]] = set()
        for candidate in parsed_candidates:
            dedupe_key = (
                candidate.get("title"),
                candidate.get("year"),
                candidate.get("cinemascore"),
                candidate.get("url"),
            )
            if dedupe_key in seen_keys:
                continue
            seen_keys.add(dedupe_key)
            unique_candidates.append(candidate)

        return unique_candidates

    def _try_parse_json(self, text: str) -> object | None:
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    def _search_via_api(self, title: str) -> list[dict[str, object]]:
        param_variants = [
            {"q": title},
            {"s": title},
            {"query": title},
        ]

        for params in param_variants:
            response = self.get(self.SEARCH_API_URL, params=params)
            if response is None:
                continue

            payload = self._try_parse_json(response.text)
            if payload is None:
                continue

            parsed_candidates = self._parse_api_candidates(payload)
            if parsed_candidates:
                return parsed_candidates

        return []

    def _search_via_html(self, title: str) -> list[dict[str, object]]:
        response = self.get(self.SEARCH_HTML_URL, params={"s": title})
        if response is None:
            return []

        soup = BeautifulSoup(response.text, "html.parser")
        result_articles = soup.select("main article")

        html_candidates: list[dict[str, object]] = []
        for article in result_articles:
            title_tag = article.select_one("h2 a, h3 a, a")
            if title_tag is None:
                continue

            candidate_title = title_tag.get_text(" ", strip=True)
            candidate_url = title_tag.get("href", "").strip()
            article_text = article.get_text(" ", strip=True)

            if not candidate_title:
                continue

            html_candidates.append(
                {
                    "title": candidate_title,
                    "year": self._extract_year_from_text(candidate_title)
                    or self._extract_year_from_text(article_text),
                    "cinemascore": self._extract_score_value(article_text),
                    "url": urljoin(self.BASE_SITE_URL, candidate_url) if candidate_url else None,
                }
            )

        return html_candidates

    def _fetch_candidate_page_data(self, url: str) -> tuple[str | pd._libs.missing.NAType, int | None]:
        response = self.get(url)
        if response is None:
            return pd.NA, None

        page_score = self.parse(response)
        soup = BeautifulSoup(response.text, "html.parser")
        page_year = self._extract_year_from_text(soup.title.get_text(" ", strip=True) if soup.title else None)
        if page_year is None:
            page_year = self._extract_year_from_text(soup.get_text(" ", strip=True))
        return page_score, page_year

    def _rank_candidate(
        self,
        candidate: dict[str, object],
        normalized_title: str,
        release_year: int | None,
    ) -> tuple[int, int, int]:
        candidate_title = str(candidate.get("title") or "")
        candidate_normalized = self._normalize_title(candidate_title)
        exact_title = int(candidate_normalized == normalized_title)
        partial_title = int(
            bool(candidate_normalized)
            and (
                candidate_normalized in normalized_title
                or normalized_title in candidate_normalized
            )
        )

        candidate_year = candidate.get("year")
        year_match = int(self._is_year_match(candidate_year if isinstance(candidate_year, int) else None, release_year))
        score_present = int(pd.notna(candidate.get("cinemascore")))

        return (score_present + exact_title, year_match, partial_title)

    def _fetch_cinemascore_for_movie(
        self,
        title: str,
        release_date: object,
    ) -> str | pd._libs.missing.NAType:
        normalized_title = self._normalize_title(title)
        release_year = self._extract_release_year(release_date)
        cache_key = (normalized_title, release_year)

        if cache_key in self._score_cache:
            return self._score_cache[cache_key]

        if normalized_title in self._search_cache:
            candidates = self._search_cache[normalized_title]
        else:
            api_candidates = self._search_via_api(title)
            html_candidates = self._search_via_html(title)
            candidates = api_candidates + html_candidates
            self._search_cache[normalized_title] = candidates

        if not candidates:
            self._score_cache[cache_key] = pd.NA
            return pd.NA

        ranked_candidates = sorted(
            candidates,
            key=lambda candidate: self._rank_candidate(candidate, normalized_title, release_year),
            reverse=True,
        )

        for candidate in ranked_candidates:
            candidate_year = candidate.get("year")
            candidate_year_int = candidate_year if isinstance(candidate_year, int) else None
            if not self._is_year_match(candidate_year_int, release_year):
                continue

            candidate_score = candidate.get("cinemascore")
            if pd.notna(candidate_score):
                normalized_score = self._extract_score_value(str(candidate_score))
                if pd.notna(normalized_score):
                    self._score_cache[cache_key] = normalized_score
                    return normalized_score

        for candidate in ranked_candidates[:3]:
            candidate_url = candidate.get("url")
            if not isinstance(candidate_url, str) or not candidate_url.strip():
                continue

            page_score, page_year = self._fetch_candidate_page_data(candidate_url.strip())
            if pd.isna(page_score):
                continue
            if not self._is_year_match(page_year, release_year):
                continue

            normalized_score = self._extract_score_value(str(page_score))
            if pd.notna(normalized_score):
                self._score_cache[cache_key] = normalized_score
                return normalized_score

        self._score_cache[cache_key] = pd.NA
        return pd.NA

    def enrich_with_cinemascores(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.logger.info("Input DataFrame is empty. Skipping CinemaScore enrichment.")
            return df.copy()

        enriched = df.copy()
        if "cinemascore" not in enriched.columns:
            enriched["cinemascore"] = pd.Series(pd.NA, index=enriched.index, dtype="string")

        if "title" not in enriched.columns:
            self.logger.info("Column 'title' is required for CinemaScore enrichment.")
            enriched["cinemascore"] = enriched["cinemascore"].astype("string")
            return enriched

        key_columns = ["title"]
        if "release_date" in enriched.columns:
            key_columns.append("release_date")

        unique_movies = enriched.loc[:, key_columns].drop_duplicates().reset_index(drop=True)
        total_movies = len(unique_movies)
        score_records: list[dict[str, object]] = []

        for index, row in unique_movies.iterrows():
            self.logger.info("Fetching CinemaScore: %s/%s...", index + 1, total_movies)

            title = str(row["title"])
            release_date = row["release_date"] if "release_date" in key_columns else pd.NA
            cinemascore = self._fetch_cinemascore_for_movie(title=title, release_date=release_date)

            record: dict[str, object] = {"title": row["title"], "cinemascore": cinemascore}
            if "release_date" in key_columns:
                record["release_date"] = row["release_date"]
            score_records.append(record)

        scores_df = pd.DataFrame(score_records)
        merged = enriched.merge(scores_df, on=key_columns, how="left", suffixes=("", "_fetched"))

        if "cinemascore_fetched" in merged.columns:
            merged["cinemascore"] = merged["cinemascore_fetched"].combine_first(merged["cinemascore"])
            merged = merged.drop(columns=["cinemascore_fetched"])

        merged["cinemascore"] = merged["cinemascore"].astype("string").str.strip().str.upper()
        return merged
