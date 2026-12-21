"""Data ingestion, schema checks, validation, date parsing, and cleaning."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from src.config import DATE_PART_COLUMNS, MONTH_NAME_TO_NUM, REQUIRED_COLUMNS


@dataclass
class ValidationReport:
    """Structured audit report describing raw dataset quality and cleaning actions."""

    raw_rows: int
    raw_columns: int
    cleaned_rows: int
    missing_values: Dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    invalid_dates: int = 0
    negative_adr_count: int = 0
    extreme_adr_outliers: int = 0
    iqr_adr_outliers: int = 0
    negative_numerical_count: int = 0
    zero_guest_rows: int = 0
    zero_stay_nights_rows: int = 0
    dtype_summary: Dict[str, str] = field(default_factory=dict)
    warnings: List[str] = field(default_factory=list)
    schema_valid: bool = True
    missing_required_columns: List[str] = field(default_factory=list)


def validate_schema(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Verify required columns and arrival date availability."""
    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    has_date_parts = all(col in df.columns for col in DATE_PART_COLUMNS)
    has_arrival_date = "arrival_date" in df.columns
    if not has_date_parts and not has_arrival_date:
        missing.append("arrival_date (or arrival_date_year/month/day_of_month)")
    return len(missing) == 0, missing


def parse_arrival_dates(df: pd.DataFrame) -> pd.Series:
    """Parse arrival_date reliably from year/month/day columns or arrival_date column."""
    if all(col in df.columns for col in DATE_PART_COLUMNS):
        year = pd.to_numeric(df["arrival_date_year"], errors="coerce")
        month_raw = df["arrival_date_month"]
        if pd.api.types.is_numeric_dtype(month_raw):
            month = pd.to_numeric(month_raw, errors="coerce")
        else:
            month_mapped = (
                month_raw.astype(str).str.strip().str.lower().map(MONTH_NAME_TO_NUM)
            )
            month_num = pd.to_numeric(month_raw, errors="coerce")
            month = month_mapped.fillna(month_num)
        day = pd.to_numeric(df["arrival_date_day_of_month"], errors="coerce")

        date_df = pd.DataFrame({"year": year, "month": month, "day": day})
        return pd.to_datetime(date_df, errors="coerce")

    if "arrival_date" in df.columns:
        return pd.to_datetime(df["arrival_date"], errors="coerce")

    raise ValueError("Dataset does not contain valid arrival date columns.")


def validate_and_clean_bookings(
    df_raw: pd.DataFrame,
    drop_duplicates: bool = False,
    remove_negative_adr: bool = True,
    cap_extreme_adr: Optional[float] = 1500.0,
    drop_zero_guests: bool = True,
) -> Tuple[pd.DataFrame, ValidationReport]:
    """Audit raw booking records and produce a validated, cleaned DataFrame."""
    if df_raw is None or df_raw.empty:
        raise ValueError("Uploaded or loaded dataset is empty.")

    schema_valid, missing_cols = validate_schema(df_raw)
    if not schema_valid:
        report = ValidationReport(
            raw_rows=len(df_raw),
            raw_columns=df_raw.shape[1],
            cleaned_rows=0,
            schema_valid=False,
            missing_required_columns=missing_cols,
            warnings=[f"Missing required columns: {', '.join(missing_cols)}"],
        )
        raise ValueError(f"Incompatible CSV schema. Missing: {', '.join(missing_cols)}")

    df = df_raw.copy()

    # Audit missing values and exact duplicates before cleaning
    missing_series = df.isna().sum()
    missing_values = {
        col: int(cnt) for col, cnt in missing_series.items() if int(cnt) > 0
    }
    duplicate_rows = int(df.duplicated().sum())

    # Coerce key numerical columns cleanly
    numeric_cols = [
        "is_canceled",
        "lead_time",
        "stays_in_weekend_nights",
        "stays_in_week_nights",
        "adults",
        "children",
        "babies",
        "adr",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse arrival dates
    arrival_dates = parse_arrival_dates(df)
    invalid_dates = int(arrival_dates.isna().sum())
    df["arrival_date"] = arrival_dates

    # Audit invalid numerical values
    neg_adr = int((df["adr"] < 0).sum())
    extreme_adr = int((df["adr"] > 1000).sum())

    valid_adr = df["adr"].dropna()
    iqr_outliers = 0
    if len(valid_adr) > 10:
        q1 = valid_adr.quantile(0.25)
        q3 = valid_adr.quantile(0.75)
        iqr = q3 - q1
        upper_fence = q3 + 1.5 * iqr
        lower_fence = max(0.0, q1 - 1.5 * iqr)
        iqr_outliers = int(((valid_adr < lower_fence) | (valid_adr > upper_fence)).sum())

    neg_num_cols = ["lead_time", "stays_in_weekend_nights", "stays_in_week_nights", "adults", "children", "babies"]
    neg_num_count = 0
    for col in neg_num_cols:
        if col in df.columns:
            neg_num_count += int((df[col] < 0).sum())

    # Fill missing children/babies/adults safely for guest count check
    df["adults"] = df["adults"].fillna(0)
    df["children"] = df["children"].fillna(0) if "children" in df.columns else 0
    df["babies"] = df["babies"].fillna(0) if "babies" in df.columns else 0
    df["total_guests"] = df["adults"] + df["children"] + df["babies"]
    zero_guest_rows = int((df["total_guests"] <= 0).sum())

    df["total_nights"] = (
        df["stays_in_weekend_nights"].fillna(0) + df["stays_in_week_nights"].fillna(0)
    )
    zero_stay_nights_rows = int((df["total_nights"] <= 0).sum())

    # Optional columns standardization
    if "country" in df.columns:
        df["country"] = df["country"].fillna("Unknown").astype(str)
    if "meal" in df.columns:
        df["meal"] = df["meal"].fillna("Undefined").astype(str)
    if "market_segment" in df.columns:
        df["market_segment"] = df["market_segment"].fillna("Undefined").astype(str)
    if "distribution_channel" in df.columns:
        df["distribution_channel"] = df["distribution_channel"].fillna("Undefined").astype(str)

    # Apply cleaning rules transparently
    warnings: List[str] = []

    if invalid_dates > 0:
        df = df[df["arrival_date"].notna()].copy()
        warnings.append(f"Dropped {invalid_dates:,} records with invalid arrival dates.")

    if df["adr"].isna().sum() > 0:
        na_adr = int(df["adr"].isna().sum())
        df = df[df["adr"].notna()].copy()
        warnings.append(f"Dropped {na_adr:,} records with non-numeric or missing ADR.")

    if remove_negative_adr and neg_adr > 0:
        df = df[df["adr"] >= 0].copy()
        warnings.append(f"Removed {neg_adr:,} records with negative ADR (< 0).")

    if cap_extreme_adr is not None:
        capped_cnt = int((df["adr"] > cap_extreme_adr).sum())
        if capped_cnt > 0:
            df.loc[df["adr"] > cap_extreme_adr, "adr"] = float(cap_extreme_adr)
            warnings.append(
                f"Capped {capped_cnt:,} extreme ADR values above {cap_extreme_adr:.0f}."
            )

    if drop_zero_guests and zero_guest_rows > 0:
        before = len(df)
        df = df[df["total_guests"] > 0].copy()
        removed = before - len(df)
        if removed > 0:
            warnings.append(f"Removed {removed:,} records with zero total guests.")

    if drop_duplicates and duplicate_rows > 0:
        before = len(df)
        df = df.drop_duplicates().copy()
        removed = before - len(df)
        warnings.append(f"Removed {removed:,} exact duplicate rows.")
    elif duplicate_rows > 0:
        warnings.append(
            f"Retained {duplicate_rows:,} exact duplicate rows (may represent identical group/multi-room bookings)."
        )

    # Clean derived calendar columns
    df["arrival_date"] = pd.to_datetime(df["arrival_date"]).dt.normalize()
    df["arrival_year"] = df["arrival_date"].dt.year
    df["arrival_month_num"] = df["arrival_date"].dt.month
    df["arrival_month_name"] = df["arrival_date"].dt.strftime("%B")
    df["arrival_day_of_week"] = df["arrival_date"].dt.day_name()
    df["is_weekend_arrival"] = df["arrival_date"].dt.dayofweek >= 5
    df["is_canceled"] = df["is_canceled"].fillna(0).astype(int).clip(0, 1)

    # Estimated booking value (NOT confirmed room-night revenue)
    df["estimated_booking_value"] = np.where(
        df["is_canceled"] == 0,
        df["adr"] * df["total_nights"].clip(lower=0),
        0.0,
    )

    dtype_summary = {col: str(dtype) for col, dtype in df.dtypes.items()}

    report = ValidationReport(
        raw_rows=len(df_raw),
        raw_columns=df_raw.shape[1],
        cleaned_rows=len(df),
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
        invalid_dates=invalid_dates,
        negative_adr_count=neg_adr,
        extreme_adr_outliers=extreme_adr,
        iqr_adr_outliers=iqr_outliers,
        negative_numerical_count=neg_num_count,
        zero_guest_rows=zero_guest_rows,
        zero_stay_nights_rows=zero_stay_nights_rows,
        dtype_summary=dtype_summary,
        warnings=warnings,
        schema_valid=True,
        missing_required_columns=[],
    )
    return df, report


def load_csv_from_path(path: Path) -> pd.DataFrame:
    """Load CSV from disk safely."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}")
    return pd.read_csv(path)
