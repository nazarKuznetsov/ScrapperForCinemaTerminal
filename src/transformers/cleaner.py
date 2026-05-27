from __future__ import annotations

import logging

import pandas as pd


BUDGET_LOW_THRESHOLD = 30_000_000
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
    categorized["budget_tier"] = pd.cut(
        budget_values,
        bins=BUDGET_BINS,
        labels=BUDGET_LABELS,
        include_lowest=True,
        right=False,
    ).astype("string")
    return categorized


def calculate_true_friday(df: pd.DataFrame) -> pd.DataFrame:
    calculated = df.copy()
    required_columns = {"friday_gross", "thursday_preview"}
    if calculated.empty or not required_columns.issubset(calculated.columns):
        return calculated

    friday_gross = pd.to_numeric(calculated.loc[:, "friday_gross"], errors="coerce")
    thursday_preview = pd.to_numeric(calculated.loc[:, "thursday_preview"], errors="coerce")
    can_calculate = friday_gross.notna() & thursday_preview.notna()

    existing_true_friday = (
        pd.to_numeric(calculated.loc[:, "true_friday"], errors="coerce")
        if "true_friday" in calculated.columns
        else pd.Series(pd.NA, index=calculated.index, dtype="Float64")
    )
    calculated["true_friday"] = (friday_gross - thursday_preview).where(
        can_calculate, existing_true_friday
    )
    return calculated


def apply_qa_filters(df: pd.DataFrame) -> pd.DataFrame:
    filtered = df.copy()
    required_columns = {"opening_weekend_total", "true_friday", "saturday_gross"}
    if filtered.empty or not required_columns.issubset(filtered.columns):
        return filtered

    opening_weekend_total = pd.to_numeric(filtered.loc[:, "opening_weekend_total"], errors="coerce")
    true_friday = pd.to_numeric(filtered.loc[:, "true_friday"], errors="coerce")
    saturday_gross = pd.to_numeric(filtered.loc[:, "saturday_gross"], errors="coerce")

    all_checks_available = (
        opening_weekend_total.notna() & true_friday.notna() & saturday_gross.notna()
    )
    qa_pass = (
        opening_weekend_total.ge(5_000_000)
        & true_friday.ge(0)
        & saturday_gross.notna()
    )
    keep_mask = (~all_checks_available) | qa_pass
    return filtered.loc[keep_mask].copy()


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
                "production_budget",
                "thursday_preview",
                "friday_gross",
                "saturday_gross",
                "sunday_gross",
                "opening_weekend_total",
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
        for column_name in target_columns:
            df[column_name] = pd.to_numeric(numeric_strings[column_name], errors="coerce")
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
        for column_name in target_columns:
            df[column_name] = (
                pd.to_numeric(integer_strings[column_name], errors="coerce")
                .round()
                .astype("Int64")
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
        for column_name in target_columns:
            df[column_name] = pd.to_numeric(float_strings[column_name], errors="coerce").astype(
                "Float64"
            )
        return df

    def _standardize_dates(self, df: pd.DataFrame) -> pd.DataFrame:
        target_columns = df.columns.intersection(self.date_columns)
        if target_columns.empty:
            return df

        parsed_dates = df.loc[:, target_columns].apply(pd.to_datetime, errors="coerce")
        for column_name in target_columns:
            df[column_name] = parsed_dates[column_name]
        return df

    def _normalize_known_text_fields(self, df: pd.DataFrame) -> pd.DataFrame:
        if "title" in df.columns:
            df["title"] = df.loc[:, "title"].astype("string").str.strip()
        if "genre" in df.columns:
            df["genre"] = df.loc[:, "genre"].astype("string").str.strip()
        if "budget_tier" in df.columns:
            df["budget_tier"] = df.loc[:, "budget_tier"].astype("string").str.strip()
        if "cinemascore" in df.columns:
            df["cinemascore"] = (
                df.loc[:, "cinemascore"].astype("string").str.strip().str.upper()
            )
        return df

    def _normalize_true_friday(self, df: pd.DataFrame) -> pd.DataFrame:
        if "true_friday" not in df.columns:
            return df

        df["true_friday"] = pd.to_numeric(df.loc[:, "true_friday"], errors="coerce")
        return df
