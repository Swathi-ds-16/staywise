"""Page 4: Demand Forecasting Pipeline."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import MODEL_PATH, PALETTE
from src.database import save_forecast_records
from src.forecasting import train_and_evaluate_forecaster
from src.ui_theme import render_kpi_card, render_page_header, style_plotly_figure


def render(
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]],
    hotel_filter: str,
) -> Optional[Dict[str, Any]]:
    render_page_header(
        "Demand Forecasting",
        "Chronological CPU-optimized ML forecasting pipeline with Naive baseline benchmarking and 7-day / 30-day forward estimates.",
    )

    st.warning(
        "**Important Scope Note:** The Hotel Booking Demand dataset contains completed historical booking records "
        "by arrival date—not live historical booking-curve pickup snapshots. Therefore, generated forecasts are "
        "**historical-pattern arrival estimates**, not live booking pickup predictions."
    )

    if df is None or df.empty:
        st.error("No dataset loaded. Please visit **Data Management** first.")
        return forecast_bundle

    with st.container():
        c1, c2, c3 = st.columns([1.2, 1, 1])
        with c1:
            model_choice = st.selectbox(
                "Model Selection (n_jobs=1, CPU-optimized)",
                [
                    "Auto (Best Validation MAE)",
                    "HistGradientBoostingRegressor",
                    "RandomForestRegressor",
                ],
            )
        with c2:
            exclude_canceled = st.checkbox(
                "Forecast non-canceled arrivals only",
                value=False,
                help="Unchecked forecasts total arrival bookings; checked forecasts realized non-canceled arrivals.",
            )
        with c3:
            st.write("")
            train_clicked = st.button("Train & Evaluate Model", type="primary", use_container_width=True)

    if train_clicked:
        with st.spinner("Training chronological forecasting models (CPU-only, n_jobs=1)..."):
            try:
                bundle = train_and_evaluate_forecaster(
                    df=df,
                    hotel_filter=hotel_filter,
                    exclude_canceled=exclude_canceled,
                    preferred_model=model_choice,
                    save_path=MODEL_PATH,
                )
                st.session_state["forecast_bundle"] = bundle
                forecast_bundle = bundle
                st.success(
                    f"Trained **{bundle['chosen_model_name']}** and saved artifact to `{MODEL_PATH.name}`."
                )
            except Exception as exc:
                st.error(f"Forecast training failed: {exc}")
                return forecast_bundle

    if forecast_bundle is None:
        st.info("Click **Train & Evaluate Model** to run the chronological train/validation/test pipeline.")
        return None

    # Show active model KPIs (Test split metrics - never labeled as accuracy!)
    test_m = forecast_bundle["chosen_test_metrics"]
    naive_m = forecast_bundle["naive_test_metrics"]
    split = forecast_bundle["split_info"]

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        target_label = "Non-canceled" if forecast_bundle.get("exclude_canceled") else "Total arrivals"
        render_kpi_card(
            "Selected Model",
            forecast_bundle["chosen_model_name"].replace("Regressor", ""),
            f"Scope: {forecast_bundle['hotel_filter']} ({target_label})",
            PALETTE["navy"],
        )
    with k2:
        render_kpi_card(
            "Test MAE",
            f"{test_m['MAE']:.2f}",
            f"Naive Lag-7 MAE: {naive_m['MAE']:.2f}",
            PALETTE["teal"],
        )
    with k3:
        render_kpi_card(
            "Test RMSE",
            f"{test_m['RMSE']:.2f}",
            f"Naive Lag-7 RMSE: {naive_m['RMSE']:.2f}",
            PALETTE["blue"],
        )
    with k4:
        render_kpi_card(
            "Test WAPE / sMAPE",
            f"{test_m['WAPE (%)']:.2f}% / {test_m['sMAPE (%)']:.2f}%",
            "Regression error metrics (lower is better)",
            PALETTE["amber"],
        )

    st.caption(
        f"**Chronological Split:** Train `{split['train_range']}` ({split['train_rows']} days) | "
        f"Validation `{split['val_range']}` ({split['val_rows']} days) | "
        f"Test `{split['test_range']}` ({split['test_rows']} days)."
    )

    tab_eval, tab_7d, tab_30d = st.tabs(
        ["Model Evaluation (Test Split)", "7-Day Forecast", "30-Day Forecast"]
    )

    with tab_eval:
        st.subheader("Naive Baseline vs. ML Models (Validation & Test Error Metrics)")
        st.dataframe(forecast_bundle["metrics_table"], use_container_width=True, hide_index=True)

        comp = forecast_bundle["test_comparison_df"]
        fig_eval = go.Figure()
        fig_eval.add_trace(
            go.Scatter(
                x=comp["arrival_date"],
                y=comp["actual_bookings"],
                name="Actual Bookings",
                line=dict(color=PALETTE["navy"], width=2.2),
            )
        )
        fig_eval.add_trace(
            go.Scatter(
                x=comp["arrival_date"],
                y=comp["naive_lag7_pred"],
                name="Naive Baseline (Lag-7)",
                line=dict(color="#94A3B8", width=1.6, dash="dot"),
            )
        )
        fig_eval.add_trace(
            go.Scatter(
                x=comp["arrival_date"],
                y=comp["ml_pred"],
                name=forecast_bundle["chosen_model_name"],
                line=dict(color=PALETTE["teal"], width=2.2),
            )
        )
        fig_eval.update_layout(
            title="Held-Out Test Split: Actual vs. Naive Baseline vs. ML Forecast",
            yaxis_title="Daily Bookings",
        )
        st.plotly_chart(style_plotly_figure(fig_eval, 390), use_container_width=True)

    with tab_7d:
        f7 = forecast_bundle["forecast_7d"]
        _render_forecast_horizon(
            forecast_bundle["daily_history_df"],
            f7,
            horizon_days=7,
            model_name=forecast_bundle["chosen_model_name"],
            hotel_filter=forecast_bundle["hotel_filter"],
        )

    with tab_30d:
        f30 = forecast_bundle["forecast_30d"]
        _render_forecast_horizon(
            forecast_bundle["daily_history_df"],
            f30,
            horizon_days=30,
            model_name=forecast_bundle["chosen_model_name"],
            hotel_filter=forecast_bundle["hotel_filter"],
        )

    return forecast_bundle


def _render_forecast_horizon(
    history_df: pd.DataFrame,
    forecast_df: pd.DataFrame,
    horizon_days: int,
    model_name: str,
    hotel_filter: str,
) -> None:
    recent_hist = history_df.tail(45)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent_hist["arrival_date"],
            y=recent_hist["bookings"],
            name="Historical Daily Bookings (Last 45d)",
            line=dict(color=PALETTE["navy"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_date"],
            y=forecast_df["upper_estimate"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_date"],
            y=forecast_df["lower_estimate"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor="rgba(13, 148, 136, 0.16)",
            name="Heuristic Error Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=forecast_df["target_date"],
            y=forecast_df["predicted_bookings"],
            name=f"{horizon_days}-Day Pattern Estimate",
            mode="lines+markers",
            line=dict(color=PALETTE["teal"], width=2.5),
        )
    )
    fig.update_layout(
        title=f"{horizon_days}-Day Historical-Pattern Demand Estimate ({hotel_filter})",
        yaxis_title="Estimated Daily Bookings",
    )
    st.plotly_chart(style_plotly_figure(fig, 360), use_container_width=True)

    c1, c2 = st.columns([2, 1])
    with c1:
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)
    with c2:
        st.metric("Mean Estimated Daily Demand", f"{forecast_df['predicted_bookings'].mean():.1f}")
        st.metric("Total Horizon Bookings Est.", f"{forecast_df['predicted_bookings'].sum():,.0f}")
        if st.button(f"Save {horizon_days}-Day Forecast to SQLite", key=f"save_fc_{horizon_days}", use_container_width=True):
            run_id = save_forecast_records(
                forecast_df=forecast_df,
                model_name=model_name,
                hotel_filter=hotel_filter,
                horizon_days=horizon_days,
            )
            st.success(f"Saved {horizon_days}-day forecast to SQLite (Run ID: `{run_id}`).")
