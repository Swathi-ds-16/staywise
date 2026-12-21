"""Page 11: Reports & CSV Exports."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.config import MODEL_PATH
from src.database import get_forecast_records, get_inventory_entries, get_pricing_recommendations
from src.metrics import compute_historical_booking_kpis, compute_inventory_kpis
from src.ui_theme import render_page_header


def build_active_forecast_export_df(forecast_bundle: Dict[str, Any], horizon_days: int = 30) -> pd.DataFrame:
    """Format active session forecast with model, scope, target, horizon, and generation timestamp metadata."""
    key = "forecast_7d" if horizon_days == 7 else "forecast_30d"
    fc_df = forecast_bundle[key].sort_values("target_date", ascending=True).reset_index(drop=True).copy()
    generated_at = forecast_bundle.get("generated_at")
    if not generated_at and MODEL_PATH.exists():
        generated_at = datetime.fromtimestamp(MODEL_PATH.stat().st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    generated_at = generated_at or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    target_scope = "Non-canceled arrivals only" if forecast_bundle.get("exclude_canceled") else "Total arrivals"

    fc_df.insert(0, "generated_at", generated_at)
    fc_df.insert(0, "horizon_days", int(len(fc_df)))
    fc_df.insert(0, "forecast_target", target_scope)
    fc_df.insert(0, "hotel_scope", forecast_bundle.get("hotel_filter", "All Hotels"))
    fc_df.insert(0, "model_name", forecast_bundle["chosen_model_name"])
    return fc_df


def prepare_saved_forecasts_export_df(saved_fc: pd.DataFrame) -> pd.DataFrame:
    """Order saved forecast runs newest run first with target_date ascending within each run."""
    if saved_fc is None or saved_fc.empty:
        return saved_fc
    return saved_fc.sort_values(
        by=["created_at", "run_id", "target_date"],
        ascending=[False, False, True],
    ).reset_index(drop=True)


def render(
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]],
    hotel_filter: str,
) -> None:
    render_page_header(
        "Reports & CSV Exports",
        "Download audit-ready CSV exports for demand forecasts, pricing recommendations, and revenue summaries.",
    )

    tab_fc, tab_pr, tab_rev = st.tabs(
        ["Demand Forecast Exports", "Pricing Recommendations Export", "Revenue & Inventory Report"]
    )

    with tab_fc:
        saved_fc = get_forecast_records(limit=500)
        if not saved_fc.empty:
            saved_fc_export = prepare_saved_forecasts_export_df(saved_fc)
            st.subheader("Saved Forecast Runs (SQLite Historical Snapshots)")
            st.caption(
                "Persisted forecast runs saved to SQLite when clicking **Save Forecast to SQLite**. "
                "Earlier runs may reflect different training configurations (e.g., total arrivals vs. non-canceled arrivals)."
            )
            st.dataframe(saved_fc_export, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Saved Forecasts CSV",
                data=saved_fc_export.to_csv(index=False).encode("utf-8"),
                file_name="staywise_saved_forecasts.csv",
                mime="text/csv",
            )
        if forecast_bundle is not None:
            st.subheader("Active Model 30-Day Forecast (Current Joblib / Session)")
            f30_export = build_active_forecast_export_df(forecast_bundle, horizon_days=30)
            target_label = f30_export["forecast_target"].iloc[0]
            scope_label = f30_export["hotel_scope"].iloc[0]
            gen_ts = f30_export["generated_at"].iloc[0]
            st.caption(
                f"Model: **{forecast_bundle['chosen_model_name']}** | Scope: **{scope_label}** | "
                f"Target: **{target_label}** | Mean: **{f30_export['predicted_bookings'].mean():.2f} bookings/day** | "
                f"Generated: `{gen_ts}`. Dates follow immediately after the dataset's final arrival date."
            )
            st.dataframe(f30_export, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Active 30-Day Forecast CSV",
                data=f30_export.to_csv(index=False).encode("utf-8"),
                file_name="staywise_active_30d_forecast.csv",
                mime="text/csv",
            )
        if saved_fc.empty and forecast_bundle is None:
            st.info("No forecasts available yet. Train and save a forecast on the **Demand Forecasting** page.")

    with tab_pr:
        recs_df = get_pricing_recommendations(limit=500)
        if not recs_df.empty:
            st.dataframe(recs_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Pricing Recommendations CSV",
                data=recs_df.to_csv(index=False).encode("utf-8"),
                file_name="staywise_pricing_recommendations.csv",
                mime="text/csv",
            )
        else:
            st.info("No pricing recommendations saved yet. Generate and save one on the **Dynamic Pricing Engine** page.")

    with tab_rev:
        inv_df = get_inventory_entries(hotel_filter)
        inv_kpis = compute_inventory_kpis(inv_df)
        rows = []

        if inv_kpis["has_valid_inventory"]:
            rows.append(
                {
                    "Section": "Verified Inventory KPIs (SQLite)",
                    "Scope": hotel_filter,
                    "Available_Room_Nights": inv_kpis["total_available_room_nights"],
                    "Rooms_Sold": inv_kpis["total_rooms_sold"],
                    "Occupancy_Pct": inv_kpis["occupancy_pct"],
                    "Room_Revenue": inv_kpis["total_room_revenue"],
                    "ADR": inv_kpis["adr"],
                    "RevPAR": inv_kpis["revpar"],
                }
            )
        if df is not None and not df.empty:
            hk = compute_historical_booking_kpis(df)
            rows.append(
                {
                    "Section": "Historical Bookings Estimate (CSV)",
                    "Scope": hotel_filter,
                    "Total_Bookings": hk["total_bookings"],
                    "Cancellation_Rate_Pct": hk["cancellation_rate_pct"],
                    "Mean_ADR_CSV": hk["mean_adr"],
                    "Est_Booking_Value_CSV": hk["estimated_booking_value"],
                    "Date_Range": f"{hk['date_min']} to {hk['date_max']}",
                }
            )

        if rows:
            rep_ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
            for r in rows:
                r["Generated_At"] = rep_ts
            rep_df = pd.DataFrame(rows)
            st.dataframe(rep_df, use_container_width=True, hide_index=True)
            st.download_button(
                "Download Revenue Summary Report CSV",
                data=rep_df.to_csv(index=False).encode("utf-8"),
                file_name="staywise_revenue_report.csv",
                mime="text/csv",
            )
        else:
            st.info("No revenue or dataset metrics available to export.")
