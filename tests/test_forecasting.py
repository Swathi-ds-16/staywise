"""Tests for demand forecasting pipeline, metrics, and Joblib persistence."""

import numpy as np
import pandas as pd
import pytest

from src.forecasting import (
    FEATURE_COLUMNS,
    aggregate_daily_demand,
    compute_regression_metrics,
    create_forecast_features,
    load_saved_forecaster,
    train_and_evaluate_forecaster,
)


def _make_synthetic_daily_bookings(num_days: int = 160) -> pd.DataFrame:
    """Create synthetic bookings across num_days with realistic weekly seasonality."""
    rng = np.random.default_rng(42)
    dates = pd.date_range("2016-01-01", periods=num_days, freq="D")
    rows = []
    for d in dates:
        # Higher bookings on Fri/Sat
        base_n = 24 if d.dayofweek in (4, 5) else 15
        n_bookings = int(max(5, base_n + rng.integers(-3, 4)))
        for _ in range(n_bookings):
            rows.append(
                {
                    "hotel": "City Hotel",
                    "arrival_date": d,
                    "is_canceled": 0,
                    "adr": 100.0 + d.dayofweek * 5.0,
                }
            )
    return pd.DataFrame(rows)


def test_regression_metrics_values():
    y_true = np.array([100.0, 200.0])
    y_pred = np.array([110.0, 190.0])
    m = compute_regression_metrics(y_true, y_pred)
    assert m.mae == pytest.approx(10.0)
    assert m.rmse == pytest.approx(10.0)
    assert m.wape_pct == pytest.approx((20.0 / 300.0) * 100.0)
    assert m.smape_pct > 0.0


def test_feature_creation_has_no_target_leakage():
    df = _make_synthetic_daily_bookings(60)
    daily = aggregate_daily_demand(df)
    feat = create_forecast_features(daily)

    # Row 28 rolling_mean_7 must equal mean of rows 21..27 (shifted by 1, excluding row 28)
    expected_r7 = daily["bookings"].iloc[21:28].mean()
    assert feat["rolling_mean_7"].iloc[28] == pytest.approx(expected_r7)
    assert feat["lag_1"].iloc[28] == pytest.approx(daily["bookings"].iloc[27])
    assert feat["lag_7"].iloc[28] == pytest.approx(daily["bookings"].iloc[21])
    for col in FEATURE_COLUMNS:
        assert col in feat.columns


def test_full_forecasting_pipeline_and_joblib_persistence(tmp_path):
    df = _make_synthetic_daily_bookings(160)
    model_file = tmp_path / "test_forecaster.joblib"

    bundle = train_and_evaluate_forecaster(
        df=df,
        hotel_filter="All Hotels",
        preferred_model="RandomForestRegressor",
        save_path=model_file,
    )

    assert model_file.exists()
    assert bundle["chosen_model_name"] == "RandomForestRegressor"
    assert len(bundle["forecast_7d"]) == 7
    assert len(bundle["forecast_30d"]) == 30
    assert (bundle["forecast_7d"]["predicted_bookings"] >= 0).all()
    assert (bundle["forecast_30d"]["predicted_bookings"] >= 0).all()
    assert "MAE" in bundle["chosen_test_metrics"]
    assert "RMSE" in bundle["chosen_test_metrics"]
    assert "WAPE (%)" in bundle["chosen_test_metrics"]
    assert "sMAPE (%)" in bundle["chosen_test_metrics"]

    loaded = load_saved_forecaster(model_file)
    assert loaded is not None
    assert loaded["chosen_model_name"] == "RandomForestRegressor"


def test_short_series_raises_value_error(tmp_path):
    df = _make_synthetic_daily_bookings(40)
    with pytest.raises(ValueError, match="60 feature-ready daily rows"):
        train_and_evaluate_forecaster(df=df, save_path=tmp_path / "unused.joblib")


def test_forecast_date_ranges_and_recursive_continuity():
    df = _make_synthetic_daily_bookings(120)
    bundle = train_and_evaluate_forecaster(
        df=df,
        hotel_filter="All Hotels",
        preferred_model="HistGradientBoostingRegressor",
        save_path=None,
    )
    last_hist_date = pd.to_datetime(bundle["daily_history_df"]["arrival_date"].max())
    f7 = bundle["forecast_7d"]
    f30 = bundle["forecast_30d"]

    expected_7 = pd.date_range(last_hist_date + pd.Timedelta(days=1), periods=7, freq="D")
    expected_30 = pd.date_range(last_hist_date + pd.Timedelta(days=1), periods=30, freq="D")
    assert list(pd.to_datetime(f7["target_date"])) == list(expected_7)
    assert list(pd.to_datetime(f30["target_date"])) == list(expected_30)
    assert (f30["lower_estimate"] <= f30["predicted_bookings"]).all()
    assert (f30["predicted_bookings"] <= f30["upper_estimate"]).all()
    assert list(f7["predicted_bookings"]) == list(f30["predicted_bookings"].iloc[:7])
    assert "generated_at" in bundle and "UTC" in bundle["generated_at"]


def test_load_saved_forecaster_handles_missing_and_corrupted_files(tmp_path):
    missing_file = tmp_path / "missing.joblib"
    assert load_saved_forecaster(missing_file) is None

    corrupted_file = tmp_path / "corrupt.joblib"
    corrupted_file.write_bytes(b"not-a-valid-joblib-archive")
    assert load_saved_forecaster(corrupted_file) is None
