from __future__ import annotations

import logging

import pandas as pd


BUDGET_LOW_THRESHOLD = 50_000_000
BUDGET_MID_THRESHOLD = 100_000_000
_BUDGET_EPSILON = 1e-9
BUDGET_BINS = [
    float("-inf"),
    BUDGET_LOW_THRESHOLD,
    BUDGET_MID_THRESHOLD + _BUDGET_EPSILON,
    float("inf"),
]
BUDGET_LABELS = ["Low", "Mid", "High"]


def categorize_budget(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    categorized = df.copy()
    if categorized.empty or col_name not in categorized.columns:
        return categorized

    budget_values = pd.to_numeric(categorized.loc[:, col_name], errors="coerce")
    categorized.loc[:, "budget_tier"] = pd.cut(
        budget_values,
        bins=BUDGET_BINS,
        labels=BUDGET_LABELS,
        include_lowest=True,
        right=False,
    ).astype("string")
    return categorized


class MovieDataCleaner:
    def __init__(
        self,
        currency_columns: list[str] | None = None,
        integer_columns: list[str] | None = None,
        float_columns: list[str] | None = None,
        date_columns: list[str] | None = None,
    ) -> None:
        self.logger = logging.getLogger(self.__class__.__name__)
        self.currency_columns = pd.Index(
            currency_columns
            if currency_columns is not None
            else [
                "budget",
                "opening_weekend",
                "domestic_gross",
                "international_gross",
                "worldwide_gross",
            ]
        )
        self.integer_columns = pd.Index(integer_columns if integer_columns is not None else ["rt_audience"])
        self.float_columns = pd.Index(float_columns if float_columns is not None else ["cs_val"])
        self.date_columns = pd.Index(date_columns if date_columns is not None else ["release_date"])

    def clean(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            self.logger.info("Input DataFrame is empty. Nothing to clean.")
            return df.copy()

        cleaned = df.copy()
        cleaned.columns = cleaned.columns.str.strip().str.lower()

        cleaned = self._normalize_currency_columns(cleaned)
        cleaned = self._convert_integer_columns(cleaned)
        cleaned = self._convert_float_columns(cleaned)
        cleaned = self._standardize_dates(cleaned)
        cleaned = self._normalize_known_text_fields(cleaned)
        cleaned = self._normalize_true_friday(cleaned)

        self.logger.info("Data cleaning completed. Rows: %s", len(cleaned))
        return cleaned

    def _normalize_currency_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        target_columns = df.columns.intersection(self.currency_columns)
        if target_columns.empty:
            return df

        numeric_strings = (
            df.loc[:, target_columns]
            .astype("string")
            .replace({r"[$,]": "", r"\s+": ""}, regex=True)
            .replace("", pd.NA)
        )
        df.loc[:, target_columns] = numeric_strings.apply(pd.to_numeric, errors="coerce")
        return df

    def _convert_integer_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        target_columns = df.columns.intersection(self.integer_columns)
        if target_columns.empty:
            return df

        integer_strings = (
            df.loc[:, target_columns]
            .astype("string")
            .replace({r"[^\d\-]": ""}, regex=True)
            .replace("", pd.NA)
        )
        df.loc[:, target_columns] = (
            integer_strings.apply(pd.to_numeric, errors="coerce").round().astype("Int64")
        )
        return df

    def _convert_float_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        target_columns = df.columns.intersection(self.float_columns)
        if target_columns.empty:
            return df

        float_strings = (
            df.loc[:, target_columns]
            .astype("string")
            .replace({r"[^0-9.\-]": ""}, regex=True)
            .replace("", pd.NA)
        )
        df.loc[:, target_columns] = float_strings.apply(pd.to_numeric, errors="coerce").astype(
            "Float64"
        )
        return df

    def _standardize_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        target_columns = df.columns.intersection(self.date_columns)
        if target_columns.empty:
            return df

        parsed_dates = df.loc[:, target_columns].apply(pd.to_datetime, errors="coerce")
        df.loc[:, target_columns] = parsed_dates
        return df

    def _normalize_known_text_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        if "title" in df.columns:
            df.loc[:, "title"] = df.loc[:, "title"].astype("string").str.strip()
        if "genre" in df.columns:
            df.loc[:, "genre"] = df.loc[:, "genre"].astype("string").str.strip()
        if "budget_tier" in df.columns:
            df.loc[:, "budget_tier"] = df.loc[:, "budget_tier"].astype("string").str.strip()
        if "cinemascore" in df.columns:
            df.loc[:, "cinemascore"] = (
                df.loc[:, "cinemascore"].astype("string").str.strip().str.upper()
            )
        return df

    def _normalize_true_friday(self, df: pd.DataFrame) -> pd.DataFrame:
        if "true_friday" not in df.columns:
            return df

        df.loc[:, "true_friday"] = (
            df.loc[:, "true_friday"]
            .astype("string")
            .str.strip()
            .str.lower()
            .map(
                {
                    "true": True,
                    "false": False,
                    "yes": True,
                    "no": False,
                    "1": True,
                    "0": False,
                    "y": True,
                    "n": False,
                }
            )
            .astype("boolean")
        )
        return df
