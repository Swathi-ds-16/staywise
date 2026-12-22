"""CPU-optimized hotel booking demand forecasting pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance

from src.config import MODEL_PATH

FEATURE_COLUMNS = [
    "day_of_week",
    "day_of_month",
    "month",
    "week_of_year",
    "is_weekend",
    "day_of_year",
    "sin_doy",
    "cos_doy",
    "sin_dow",
    "cos_dow",
    "lag_1",
    "lag_7",
    "lag_14",
    "lag_28",
    "rolling_mean_7",
    "rolling_mean_14",
    "rolling_mean_28",
    "rolling_std_7",
]


@dataclass
class RegressionMetrics:
    """Standard forecasting error metrics (never labeled as accuracy)."""

    mae: float
    rmse: float
    wape_pct: float
    smape_pct: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "MAE": round(self.mae, 2),
            "RMSE": round(self.rmse, 2),
            "WAPE (%)": round(self.wape_pct, 2),
            "sMAPE (%)": round(self.smape_pct, 2),
        }


def compute_regression_metrics(
    y_true: np.ndarray, y_pred: np.ndarray
) -> RegressionMetrics:
    """Compute MAE, RMSE, WAPE (%), and sMAPE (%)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    y_pred = np.maximum(0.0, y_pred)

    errors = y_true - y_pred
    abs_errors = np.abs(errors)

    mae = float(np.mean(abs_errors))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    denom_sum = float(np.sum(np.abs(y_true)))
    wape_pct = float((np.sum(abs_errors) / denom_sum) * 100.0) if denom_sum > 0 else 0.0

    smape_denom = np.abs(y_true) + np.abs(y_pred)
    with np.errstate(divide="ignore", invalid="ignore"):
        smape_terms = np.where(smape_denom == 0, 0.0, (2.0 * abs_errors) / smape_denom)
    smape_pct = float(np.mean(smape_terms) * 100.0)

    return RegressionMetrics(mae=mae, rmse=rmse, wape_pct=wape_pct, smape_pct=smape_pct)


def aggregate_daily_demand(
    df: pd.DataFrame,
    hotel_filter: str = "All Hotels",
    exclude_canceled: bool = False,
) -> pd.DataFrame:
    """Aggregate booking records by arrival_date into a continuous daily series."""
    if df is None or df.empty:
        raise ValueError("Cannot aggregate demand from an empty dataset.")
    if "arrival_date" not in df.columns:
        raise ValueError("arrival_date column is required for demand aggregation.")

    subset = df.copy()
    if hotel_filter and hotel_filter != "All Hotels" and "hotel" in subset.columns:
        subset = subset[subset["hotel"] == hotel_filter]

    if exclude_canceled and "is_canceled" in subset.columns:
        subset = subset[subset["is_canceled"] == 0]

    if subset.empty:
        raise ValueError(f"No booking records found for filter '{hotel_filter}'.")

    daily = (
        subset.groupby("arrival_date", as_index=False)
        .agg(
            bookings=("arrival_date", "size"),
            mean_adr=("adr", "mean"),
        )
        .sort_values("arrival_date")
    )

    full_dates = pd.date_range(
        start=daily["arrival_date"].min(),
        end=daily["arrival_date"].max(),
        freq="D",
    )
    daily = (
        daily.set_index("arrival_date")
        .reindex(full_dates)
        .rename_axis("arrival_date")
        .reset_index()
    )
    daily["bookings"] = daily["bookings"].fillna(0).astype(float)
    daily["mean_adr"] = daily["mean_adr"].ffill().bfill().fillna(0.0)
    return daily


def _build_calendar_features(dates: pd.Series) -> pd.DataFrame:
    """Generate deterministic calendar and cyclical features from dates."""
    dt = pd.to_datetime(dates)
    dow = dt.dt.dayofweek
    doy = dt.dt.dayofyear
    return pd.DataFrame(
        {
            "day_of_week": dow,
            "day_of_month": dt.dt.day,
            "month": dt.dt.month,
            "week_of_year": dt.dt.isocalendar().week.astype(int),
            "is_weekend": (dow >= 5).astype(int),
            "day_of_year": doy,
            "sin_doy": np.sin(2.0 * np.pi * doy / 365.25),
            "cos_doy": np.cos(2.0 * np.pi * doy / 365.25),
            "sin_dow": np.sin(2.0 * np.pi * dow / 7.0),
            "cos_dow": np.cos(2.0 * np.pi * dow / 7.0),
        },
        index=dates.index,
    )


def create_forecast_features(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free calendar, lag, and shifted rolling features."""
    df = daily_df.sort_values("arrival_date").reset_index(drop=True).copy()
    cal = _build_calendar_features(df["arrival_date"])
    for col in cal.columns:
        df[col] = cal[col].values

    target = df["bookings"]
    df["lag_1"] = target.shift(1)
    df["lag_7"] = target.shift(7)
    df["lag_14"] = target.shift(14)
    df["lag_28"] = target.shift(28)

    shifted = target.shift(1)
    df["rolling_mean_7"] = shifted.rolling(window=7, min_periods=7).mean()
    df["rolling_mean_14"] = shifted.rolling(window=14, min_periods=14).mean()
    df["rolling_mean_28"] = shifted.rolling(window=28, min_periods=28).mean()
    df["rolling_std_7"] = shifted.rolling(window=7, min_periods=7).std().fillna(0.0)
    return df


def _make_model(model_type: str):
    """Instantiate CPU-optimized lightweight Scikit-learn regressor (n_jobs=1)."""
    if model_type == "RandomForestRegressor":
        return RandomForestRegressor(
            n_estimators=80,
            max_depth=8,
            min_samples_leaf=5,
            n_jobs=1,
            random_state=42,
        )
    if model_type == "HistGradientBoostingRegressor":
        return HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=5,
            learning_rate=0.06,
            min_samples_leaf=15,
            random_state=42,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def recursive_forecast(
    model: Any,
    history_df: pd.DataFrame,
    horizon_days: int,
    residual_std: float,
) -> pd.DataFrame:
    """Iteratively generate future daily booking estimates from the end of history."""
    if horizon_days <= 0:
        raise ValueError("horizon_days must be greater than 0.")
    hist = history_df.sort_values("arrival_date").reset_index(drop=True).copy()
    series_values = list(hist["bookings"].astype(float).values)
    last_date = pd.to_datetime(hist["arrival_date"].iloc[-1])

    rows: List[Dict[str, Any]] = []
    for step in range(1, horizon_days + 1):
        target_date = last_date + timedelta(days=step)
        n = len(series_values)
        lag_1 = series_values[-1] if n >= 1 else 0.0
        lag_7 = series_values[-7] if n >= 7 else lag_1
        lag_14 = series_values[-14] if n >= 14 else lag_7
        lag_28 = series_values[-28] if n >= 28 else lag_14

        r7 = float(np.mean(series_values[-7:])) if n >= 7 else float(np.mean(series_values))
        r14 = float(np.mean(series_values[-14:])) if n >= 14 else float(np.mean(series_values))
        r28 = float(np.mean(series_values[-28:])) if n >= 28 else float(np.mean(series_values))
        rstd7 = float(np.std(series_values[-7:], ddof=1)) if n >= 7 else 0.0

        dow = target_date.dayofweek
        doy = target_date.dayofyear
        feat_row = pd.DataFrame(
            [
                {
                    "day_of_week": dow,
                    "day_of_month": target_date.day,
                    "month": target_date.month,
                    "week_of_year": int(target_date.isocalendar().week),
                    "is_weekend": int(dow >= 5),
                    "day_of_year": doy,
                    "sin_doy": float(np.sin(2.0 * np.pi * doy / 365.25)),
                    "cos_doy": float(np.cos(2.0 * np.pi * doy / 365.25)),
                    "sin_dow": float(np.sin(2.0 * np.pi * dow / 7.0)),
                    "cos_dow": float(np.cos(2.0 * np.pi * dow / 7.0)),
                    "lag_1": lag_1,
                    "lag_7": lag_7,
                    "lag_14": lag_14,
                    "lag_28": lag_28,
                    "rolling_mean_7": r7,
                    "rolling_mean_14": r14,
                    "rolling_mean_28": r28,
                    "rolling_std_7": rstd7,
                }
            ]
        )[FEATURE_COLUMNS]

        pred = max(0.0, float(model.predict(feat_row)[0]))
        series_values.append(pred)

        # Heuristic uncertainty band widens gently with horizon
        band = 1.645 * residual_std * np.sqrt(1.0 + 0.03 * (step - 1))
        rows.append(
            {
                "target_date": target_date,
                "predicted_bookings": round(pred, 1),
                "lower_estimate": round(max(0.0, pred - band), 1),
                "upper_estimate": round(pred + band, 1),
            }
        )

    return pd.DataFrame(rows)


def train_and_evaluate_forecaster(
    df: pd.DataFrame,
    hotel_filter: str = "All Hotels",
    exclude_canceled: bool = False,
    preferred_model: str = "Auto (Best Validation MAE)",
    save_path: Optional[Path] = MODEL_PATH,
) -> Dict[str, Any]:
    """Run full chronological Train/Val/Test demand forecasting pipeline."""
    daily_df = aggregate_daily_demand(
        df, hotel_filter=hotel_filter, exclude_canceled=exclude_canceled
    )
    feat_df = create_forecast_features(daily_df)
    model_df = feat_df.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)

    if len(model_df) < 60:
        raise ValueError(
            f"At least 60 feature-ready daily rows are required after 28-day lag window (found {len(model_df)})."
        )

    n = len(model_df)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    if train_end < 30 or val_end - train_end < 10 or n - val_end < 10:
        raise ValueError("Dataset date range is too short for chronological train/val/test split.")

    train_df = model_df.iloc[:train_end].copy()
    val_df = model_df.iloc[train_end:val_end].copy()
    test_df = model_df.iloc[val_end:].copy()

    X_train, y_train = train_df[FEATURE_COLUMNS], train_df["bookings"].values
    X_val, y_val = val_df[FEATURE_COLUMNS], val_df["bookings"].values
    X_test, y_test = test_df[FEATURE_COLUMNS], test_df["bookings"].values

    # Naive Baseline: Same day last week (lag_7)
    naive_val_pred = val_df["lag_7"].values
    naive_test_pred = test_df["lag_7"].values
    naive_val_metrics = compute_regression_metrics(y_val, naive_val_pred)
    naive_test_metrics = compute_regression_metrics(y_test, naive_test_pred)

    candidates = ["HistGradientBoostingRegressor", "RandomForestRegressor"]
    candidate_results: Dict[str, Dict[str, Any]] = {}

    for name in candidates:
        mdl = _make_model(name)
        mdl.fit(X_train, y_train)
        val_pred = np.maximum(0.0, mdl.predict(X_val))
        test_pred = np.maximum(0.0, mdl.predict(X_test))

        val_m = compute_regression_metrics(y_val, val_pred)
        test_m = compute_regression_metrics(y_test, test_pred)

        candidate_results[name] = {
            "model": mdl,
            "val_metrics": val_m,
            "test_metrics": test_m,
            "val_pred": val_pred,
            "test_pred": test_pred,
        }

    if preferred_model in candidates:
        chosen_name = preferred_model
    else:
        chosen_name = min(
            candidates,
            key=lambda m: candidate_results[m]["val_metrics"].mae,
        )

    chosen_eval = candidate_results[chosen_name]
    test_residuals = y_test - chosen_eval["test_pred"]
    residual_std = float(np.std(test_residuals, ddof=1)) if len(test_residuals) > 1 else 10.0

    # Permutation importance on held-out chronological test set
    perm = permutation_importance(
        chosen_eval["model"],
        X_test,
        y_test,
        n_repeats=8,
        random_state=42,
        n_jobs=1,
        scoring="neg_mean_absolute_error",
    )
    importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "importance_mae_impact": np.round(perm.importances_mean, 4),
            "importance_std": np.round(perm.importances_std, 4),
        }
    ).sort_values("importance_mae_impact", ascending=False)

    # RandomForest native impurity importance for tree inspection
    rf_model = candidate_results["RandomForestRegressor"]["model"]
    rf_importance_df = pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS,
            "rf_importance": np.round(rf_model.feature_importances_, 4),
        }
    ).sort_values("rf_importance", ascending=False)

    # Refit chosen architecture on all available feature rows for forward 7d/30d estimates
    final_model = _make_model(chosen_name)
    final_model.fit(model_df[FEATURE_COLUMNS], model_df["bookings"].values)

    forecast_7d = recursive_forecast(final_model, daily_df, horizon_days=7, residual_std=residual_std)
    forecast_30d = recursive_forecast(final_model, daily_df, horizon_days=30, residual_std=residual_std)

    test_comparison_df = pd.DataFrame(
        {
            "arrival_date": test_df["arrival_date"].values,
            "actual_bookings": y_test,
            "naive_lag7_pred": naive_test_pred,
            "ml_pred": np.round(chosen_eval["test_pred"], 1),
        }
    )

    metrics_table = pd.DataFrame(
        [
            {"Model": "Naive Baseline (Lag-7)", "Split": "Validation", **naive_val_metrics.to_dict()},
            {"Model": "Naive Baseline (Lag-7)", "Split": "Test", **naive_test_metrics.to_dict()},
            {"Model": "HistGradientBoostingRegressor", "Split": "Validation", **candidate_results["HistGradientBoostingRegressor"]["val_metrics"].to_dict()},
            {"Model": "HistGradientBoostingRegressor", "Split": "Test", **candidate_results["HistGradientBoostingRegressor"]["test_metrics"].to_dict()},
            {"Model": "RandomForestRegressor", "Split": "Validation", **candidate_results["RandomForestRegressor"]["val_metrics"].to_dict()},
            {"Model": "RandomForestRegressor", "Split": "Test", **candidate_results["RandomForestRegressor"]["test_metrics"].to_dict()},
        ]
    )

    bundle = {
        "chosen_model_name": chosen_name,
        "hotel_filter": hotel_filter,
        "exclude_canceled": exclude_canceled,
        "feature_columns": FEATURE_COLUMNS,
        "final_model": final_model,
        "split_info": {
            "total_daily_rows": int(len(daily_df)),
            "model_rows": int(n),
            "train_rows": int(len(train_df)),
            "val_rows": int(len(val_df)),
            "test_rows": int(len(test_df)),
            "train_range": f"{train_df['arrival_date'].min().strftime('%Y-%m-%d')} to {train_df['arrival_date'].max().strftime('%Y-%m-%d')}",
            "val_range": f"{val_df['arrival_date'].min().strftime('%Y-%m-%d')} to {val_df['arrival_date'].max().strftime('%Y-%m-%d')}",
            "test_range": f"{test_df['arrival_date'].min().strftime('%Y-%m-%d')} to {test_df['arrival_date'].max().strftime('%Y-%m-%d')}",
        },
        "naive_test_metrics": naive_test_metrics.to_dict(),
        "chosen_test_metrics": chosen_eval["test_metrics"].to_dict(),
        "chosen_val_metrics": chosen_eval["val_metrics"].to_dict(),
        "metrics_table": metrics_table,
        "test_comparison_df": test_comparison_df,
        "permutation_importance_df": importance_df,
        "rf_importance_df": rf_importance_df,
        "daily_history_df": daily_df,
        "forecast_7d": forecast_7d,
        "forecast_30d": forecast_30d,
        "historical_daily_avg": round(float(daily_df["bookings"].mean()), 2),
        "residual_std": round(residual_std, 2),
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    }

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(bundle, save_path, compress=3)

    return bundle


def load_saved_forecaster(path: Path = MODEL_PATH) -> Optional[Dict[str, Any]]:
    """Load a persisted forecasting bundle from disk if available and compatible."""
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None
