"""Page 1: Executive Dashboard."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.metrics import compute_historical_booking_kpis, compute_inventory_kpis
from src.ui_theme import render_kpi_card, render_page_header, style_plotly_figure


def render(
    df: Optional[pd.DataFrame],
    inventory_df: pd.DataFrame,
    forecast_bundle: Optional[Dict[str, Any]],
    hotel_filter: str,
) -> None:
    render_page_header(
        "Executive Dashboard",
        f"Portfolio overview of historical booking demand, ADR, cancellation risk, and verified occupancy ({hotel_filter}).",
    )

    if df is None or df.empty:
        st.warning("No booking dataset is loaded. Go to **Data Management** to load or upload a CSV.")
        return

    kpis = compute_historical_booking_kpis(df)
    inv_kpis = compute_inventory_kpis(inventory_df)

    # Top KPI Row
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Total Bookings",
            f"{kpis['total_bookings']:,}",
            f"Active: {kpis['active_bookings']:,} | {kpis['date_min']} to {kpis['date_max']}",
            PALETTE["navy"],
        )
    with c2:
        render_kpi_card(
            "Cancellation Rate",
            f"{kpis['cancellation_rate_pct']:.2f}%",
            f"{kpis['canceled_bookings']:,} canceled reservations",
            PALETTE["crimson"],
        )
    with c3:
        render_kpi_card(
            "Average Daily Rate (ADR)",
            f"${kpis['mean_adr']:.2f}",
            f"Median: ${kpis['median_adr']:.2f} | Non-canceled mean: ${kpis['active_mean_adr']:.2f}",
            PALETTE["teal"],
        )
    with c4:
        if inv_kpis["has_valid_inventory"]:
            revpar_txt = (
                f"RevPAR: ${inv_kpis['revpar']:.2f} | ADR: ${inv_kpis['adr']:.2f}"
                if inv_kpis["has_revenue_data"]
                else f"{inv_kpis['total_rooms_sold']:,} / {inv_kpis['total_available_room_nights']:,} room nights"
            )
            render_kpi_card(
                "Verified Occupancy",
                f"{inv_kpis['occupancy_pct']:.1f}%",
                revpar_txt,
                PALETTE["emerald"],
            )
        else:
            render_kpi_card(
                "Occupancy & RevPAR",
                "Not Available",
                "Enter room inventory in Occupancy & Inventory Management",
                PALETTE["amber"],
            )

    st.write("")
    if not inv_kpis["has_valid_inventory"]:
        st.info(
            "**Data Integrity Notice:** The Hotel Booking Demand dataset contains reservation records, "
            "not room capacity or confirmed rooms sold. StayWise AI never assumes reservations equal rooms sold. "
            "Log actual room inventory on the **Occupancy and Inventory Management** page to unlock verified Occupancy and RevPAR."
        )

    # Secondary Historical Revenue Estimate & Forecast Outlook Row
    m1, m2, m3 = st.columns(3)
    with m1:
        render_kpi_card(
            "Est. Historical Booking Value",
            f"${kpis['estimated_booking_value']:,.0f}",
            "Non-canceled ADR × stay nights (reservation estimate, not audited room revenue)",
            PALETTE["blue"],
        )
    with m2:
        render_kpi_card(
            "Avg Stay Length & Lead Time",
            f"{kpis['avg_stay_nights']:.2f} nights",
            f"Avg booking lead time: {kpis['avg_lead_time']:.1f} days",
            PALETTE["slate"],
        )
    with m3:
        if forecast_bundle is not None:
            f7 = forecast_bundle["forecast_7d"]
            avg_7d = f7["predicted_bookings"].mean()
            fc_scope = forecast_bundle.get("hotel_filter", "All Hotels")
            fc_target = "Non-canceled" if forecast_bundle.get("exclude_canceled") else "Total arrivals"
            render_kpi_card(
                "7-Day Demand Outlook (ML)",
                f"{avg_7d:.1f} / day",
                f"{forecast_bundle['chosen_model_name']} ({fc_scope}, {fc_target}) | Test MAE: {forecast_bundle['chosen_test_metrics']['MAE']}",
                PALETTE["amber"],
            )
        else:
            render_kpi_card(
                "7-Day Demand Outlook",
                "Not Trained",
                "Run training on the Demand Forecasting page",
                PALETTE["muted"],
            )

    st.write("")

    # Charts Row 1: Monthly Booking Trends & ADR
    monthly = (
        df.assign(year_month=df["arrival_date"].dt.to_period("M").astype(str))
        .groupby("year_month", as_index=False)
        .agg(
            total_bookings=("arrival_date", "size"),
            canceled=("is_canceled", "sum"),
            mean_adr=("adr", "mean"),
        )
        .sort_values("year_month")
    )
    monthly["active_bookings"] = monthly["total_bookings"] - monthly["canceled"]

    col_left, col_right = st.columns([1.4, 1])
    with col_left:
        fig_trend = go.Figure()
        fig_trend.add_trace(
            go.Bar(
                x=monthly["year_month"],
                y=monthly["active_bookings"],
                name="Non-Canceled Bookings",
                marker_color=PALETTE["teal"],
            )
        )
        fig_trend.add_trace(
            go.Bar(
                x=monthly["year_month"],
                y=monthly["canceled"],
                name="Canceled Bookings",
                marker_color="#FCA5A5",
            )
        )
        fig_trend.add_trace(
            go.Scatter(
                x=monthly["year_month"],
                y=monthly["mean_adr"].round(2),
                name="Mean ADR ($)",
                yaxis="y2",
                mode="lines+markers",
                line=dict(color=PALETTE["amber"], width=2.5),
            )
        )
        fig_trend.update_layout(
            title="Monthly Booking Volume & Mean ADR Trend",
            barmode="stack",
            yaxis=dict(title="Reservations"),
            yaxis2=dict(title="Mean ADR ($)", overlaying="y", side="right", showgrid=False),
        )
        st.plotly_chart(style_plotly_figure(fig_trend, height=400), use_container_width=True)

    with col_right:
        if "market_segment" in df.columns:
            seg_df = (
                df.groupby("market_segment", as_index=False)
                .agg(
                    bookings=("arrival_date", "size"),
                    cancel_rate=("is_canceled", lambda s: round(s.mean() * 100, 1)),
                    mean_adr=("adr", "mean"),
                )
                .sort_values("bookings", ascending=True)
            )
            fig_seg = px.bar(
                seg_df,
                x="bookings",
                y="market_segment",
                orientation="h",
                color="cancel_rate",
                color_continuous_scale=["#0D9488", "#F59E0B", "#DC2626"],
                title="Bookings & Cancellation Rate (%) by Market Segment",
                labels={"bookings": "Bookings", "market_segment": "Market Segment", "cancel_rate": "Cancel %"},
            )
            st.plotly_chart(style_plotly_figure(fig_seg, height=400), use_container_width=True)

    # Charts Row 2: Daily Booking Pattern & Hotel Comparison
    c_a, c_b = st.columns(2)
    with c_a:
        daily_counts = (
            df.groupby("arrival_date", as_index=False)
            .agg(bookings=("arrival_date", "size"))
            .sort_values("arrival_date")
        )
        daily_counts["rolling_14d"] = daily_counts["bookings"].rolling(14, min_periods=1).mean()
        fig_daily = go.Figure()
        fig_daily.add_trace(
            go.Scatter(
                x=daily_counts["arrival_date"],
                y=daily_counts["bookings"],
                name="Daily Bookings",
                line=dict(color="#94A3B8", width=1),
                opacity=0.6,
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily_counts["arrival_date"],
                y=daily_counts["rolling_14d"].round(1),
                name="14-Day Moving Avg",
                line=dict(color=PALETTE["navy"], width=2.5),
            )
        )
        fig_daily.update_layout(title="Daily Arrival Demand with 14-Day Moving Average", yaxis_title="Bookings")
        st.plotly_chart(style_plotly_figure(fig_daily, height=340), use_container_width=True)

    with c_b:
        if "hotel" in df.columns:
            hotel_comp = (
                df.groupby("hotel", as_index=False)
                .agg(
                    bookings=("arrival_date", "size"),
                    mean_adr=("adr", "mean"),
                    cancel_rate=("is_canceled", lambda s: round(s.mean() * 100, 2)),
                )
            )
            fig_hotel = px.bar(
                hotel_comp,
                x="hotel",
                y="mean_adr",
                color="hotel",
                text=hotel_comp["mean_adr"].map(lambda x: f"${x:.2f}"),
                title="Mean ADR Comparison by Hotel Property",
                color_discrete_sequence=[PALETTE["navy"], PALETTE["teal"]],
                labels={"hotel": "Hotel", "mean_adr": "Mean ADR ($)"},
            )
            fig_hotel.update_traces(textposition="outside")
            st.plotly_chart(style_plotly_figure(fig_hotel, height=340), use_container_width=True)
