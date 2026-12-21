"""Tests for data validation, schema checking, and arrival date parsing."""

import pandas as pd
import pytest

from src.data_validation import parse_arrival_dates, validate_and_clean_bookings, validate_schema


def _make_sample_bookings() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "hotel": "City Hotel",
                "is_canceled": 0,
                "lead_time": 12,
                "arrival_date_year": 2017,
                "arrival_date_month": "July",
                "arrival_date_day_of_month": 15,
                "stays_in_weekend_nights": 1,
                "stays_in_week_nights": 2,
                "adults": 2,
                "children": 0,
                "babies": 0,
                "adr": 120.0,
            },
            {
                "hotel": "City Hotel",
                "is_canceled": 1,
                "lead_time": 45,
                "arrival_date_year": 2017,
                "arrival_date_month": "July",
                "arrival_date_day_of_month": 15,
                "stays_in_weekend_nights": 0,
                "stays_in_week_nights": 3,
                "adults": 2,
                "children": 0,
                "babies": 0,
                "adr": 135.0,
            },
        ]
    )


def test_schema_validation_missing_columns():
    df = pd.DataFrame({"hotel": ["City Hotel"], "adr": [100.0]})
    valid, missing = validate_schema(df)
    assert valid is False
    assert "is_canceled" in missing
    with pytest.raises(ValueError, match="Incompatible CSV schema"):
        validate_and_clean_bookings(df)


def test_parse_arrival_dates_handles_invalid_calendar_date():
    df = pd.DataFrame(
        {
            "arrival_date_year": [2017, 2017],
            "arrival_date_month": ["February", "July"],
            "arrival_date_day_of_month": [30, 10],  # Feb 30 is invalid
        }
    )
    parsed = parse_arrival_dates(df)
    assert pd.isna(parsed.iloc[0])
    assert parsed.iloc[1] == pd.Timestamp("2017-07-10")


def test_parse_arrival_dates_from_direct_column():
    df = pd.DataFrame({"arrival_date": ["2017-08-01", "not-a-date"]})
    parsed = parse_arrival_dates(df)
    assert parsed.iloc[0] == pd.Timestamp("2017-08-01")
    assert pd.isna(parsed.iloc[1])


def test_validation_detects_negatives_duplicates_outliers_and_zero_guests():
    base = _make_sample_bookings()
    bad_rows = pd.DataFrame(
        [
            # Exact duplicate of row 0
            base.iloc[0].to_dict(),
            # Negative ADR
            {**base.iloc[0].to_dict(), "adr": -15.0, "arrival_date_day_of_month": 16},
            # Extreme ADR outlier
            {**base.iloc[0].to_dict(), "adr": 5400.0, "arrival_date_day_of_month": 17},
            # Zero guests
            {**base.iloc[0].to_dict(), "adults": 0, "children": 0, "babies": 0, "arrival_date_day_of_month": 18},
            # Invalid date (Feb 31)
            {**base.iloc[0].to_dict(), "arrival_date_month": "February", "arrival_date_day_of_month": 31},
        ]
    )
    raw = pd.concat([base, bad_rows], ignore_index=True)

    clean, report = validate_and_clean_bookings(
        raw,
        drop_duplicates=True,
        remove_negative_adr=True,
        cap_extreme_adr=1500.0,
        drop_zero_guests=True,
    )

    assert report.raw_rows == 7
    assert report.duplicate_rows == 1
    assert report.invalid_dates == 1
    assert report.negative_adr_count == 1
    assert report.extreme_adr_outliers == 1
    assert report.zero_guest_rows == 1
    assert (clean["adr"] >= 0).all()
    assert clean["adr"].max() <= 1500.0
    assert (clean["total_guests"] > 0).all()


def test_empty_dataframe_raises_error():
    with pytest.raises(ValueError, match="empty"):
        validate_and_clean_bookings(pd.DataFrame())
