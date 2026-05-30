from __future__ import annotations

import logging

import holidays
import pandas as pd


BUDGET_MID_THRESHOLD = 30_000_000
BUDGET_HIGH_THRESHOLD = 100_000_000
BUDGET_THEATERS_MID_THRESHOLD = 2_000
BUDGET_THEATERS_HIGH_THRESHOLD = 3_500
TRUE_FRIDAY_METHOD_NOT_COMPUTABLE = "not_computable"
TRUE_FRIDAY_METHOD_REPORTED_PREVIEW_SUBTRACTED = "reported_preview_subtracted"
TRUE_FRIDAY_METHOD_FRIDAY_AS_REPORTED = "friday_as_reported_no_preview_available"


def categorize_budget(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    categorized = df.copy()
    if categorized.empty:
        return categorized

    budget_values = (
        pd.to_numeric(categorized.loc[:, col_name], errors="coerce")
        if col_name in categorized.columns
        else pd.Series(pd.NA, index=categorized.index, dtype="Float64")
    )
    theater_values = (
        pd.to_numeric(categorized.loc[:, "theaters"], errors="coerce")
        if "theaters" in categorized.columns
        else pd.Series(pd.NA, index=categorized.index, dtype="Float64")
    )

    has_budget = budget_values.notna()
    no_budget = ~has_budget

    budget_tier = pd.Series("Low", index=categorized.index, dtype="string")
    budget_tier = budget_tier.mask(
        has_budget & budget_values.ge(BUDGET_HIGH_THRESHOLD),
        "High",
    )
    budget_tier = budget_tier.mask(
        has_budget
        & budget_values.ge(BUDGET_MID_THRESHOLD)
        & budget_values.lt(BUDGET_HIGH_THRESHOLD),
        "Mid",
    )
    budget_tier = budget_tier.mask(
        no_budget & theater_values.gt(BUDGET_THEATERS_HIGH_THRESHOLD),
        "High",
    )
    budget_tier = budget_tier.mask(
        no_budget
        & theater_values.gt(BUDGET_THEATERS_MID_THRESHOLD)
        & theater_values.le(BUDGET_THEATERS_HIGH_THRESHOLD),
        "Mid",
    )

    categorized["budget_tier"] = budget_tier
    return categorized


def calculate_is_long_weekend(df: pd.DataFrame) -> pd.DataFrame:
    calculated = df.copy()
    if calculated.empty:
        calculated["is_long_weekend"] = pd.Series(dtype="int64")
        return calculated

    release_dates = (
        pd.to_datetime(
            calculated.loc[:, "release_date"],
            errors="coerce",
            format="mixed",
        ).dt.normalize()
        if "release_date" in calculated.columns
        else pd.Series(pd.NaT, index=calculated.index, dtype="datetime64[ns]")
    )
    valid_years = release_dates.dropna().dt.year.astype(int).unique().tolist()
    us_holidays = holidays.US(years=valid_years)
    holiday_dates = pd.to_datetime(pd.Index(us_holidays.keys()))

    release_month = release_dates.dt.month
    release_day = release_dates.dt.day
    winter_anomaly_mask = (
        (release_month.eq(12) & release_day.ge(18))
        | (release_month.eq(1) & release_day.le(1))
    )
    holiday_window_mask = (
        (release_dates + pd.Timedelta(days=3)).isin(holiday_dates)
        | release_dates.isin(holiday_dates)
        | (release_dates - pd.Timedelta(days=1)).isin(holiday_dates)
    )

    calculated["is_long_weekend"] = (
        release_dates.notna() & (winter_anomaly_mask | holiday_window_mask)
    ).astype(int)
    return calculated


def calculate_true_friday(df: pd.DataFrame) -> pd.DataFrame:
    calculated = df.copy()

    friday_gross = (
        pd.to_numeric(calculated.loc[:, "friday_gross"], errors="coerce")
        if "friday_gross" in calculated.columns
        else pd.Series(pd.NA, index=calculated.index, dtype="Float64")
    )
    thursday_preview = (
        pd.to_numeric(calculated.loc[:, "thursday_preview"], errors="coerce")
        if "thursday_preview" in calculated.columns
        else pd.Series(pd.NA, index=calculated.index, dtype="Float64")
    )

    has_friday = pd.notna(friday_gross)
    has_thursday = pd.notna(thursday_preview)
    preview_subtracted_mask = has_friday & has_thursday
    friday_as_reported_mask = has_friday & ~has_thursday

    calculated["true_friday"] = pd.Series(pd.NA, index=calculated.index, dtype="Float64")
    calculated["adjusted_friday_for_model"] = pd.Series(
        pd.NA, index=calculated.index, dtype="Float64"
    )
    calculated["true_friday_method"] = pd.Series(
        TRUE_FRIDAY_METHOD_NOT_COMPUTABLE,
        index=calculated.index,
        dtype="string",
    )

    true_friday_values = friday_gross - thursday_preview
    calculated["true_friday"] = calculated["true_friday"].mask(
        preview_subtracted_mask, true_friday_values
    )
    calculated["adjusted_friday_for_model"] = calculated[
        "adjusted_friday_for_model"
    ].mask(preview_subtracted_mask, true_friday_values)
    calculated["adjusted_friday_for_model"] = calculated[
        "adjusted_friday_for_model"
    ].mask(friday_as_reported_mask, friday_gross)
    calculated["true_friday_method"] = calculated["true_friday_method"].mask(
        preview_subtracted_mask, TRUE_FRIDAY_METHOD_REPORTED_PREVIEW_SUBTRACTED
    )
    calculated["true_friday_method"] = calculated["true_friday_method"].mask(
        friday_as_reported_mask, TRUE_FRIDAY_METHOD_FRIDAY_AS_REPORTED
    )
    return calculated


def calculate_adjusted_friday_for_model(df: pd.DataFrame) -> pd.DataFrame:
    return calculate_true_friday(df)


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
        self.integer_columns = pd.Index(
            integer_columns
            if integer_columns is not None
            else ["rt_audience", "theaters", "is_long_weekend"]
        )
        self.float_columns = pd.Index(
            float_columns
            if float_columns is not None
            else ["cs_val", "adjusted_friday_for_model"]
        )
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

        for column_name in target_columns:
            df[column_name] = pd.to_datetime(
                df.loc[:, column_name],
                errors="coerce",
                format="mixed",
            )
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
