"""Page 8: Revenue Analytics."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PALETTE
from src.metrics import (
    calculate_revenue_metrics,
    compute_historical_booking_kpis,
    compute_inventory_kpis,
)
from src.ui_theme import render_kpi_card, render_page_header, style_plotly_figure


def render(
    df: Optional[pd.DataFrame],
    inventory_df: pd.DataFrame,
    hotel_filter: str,
) -> None:
    render_page_header(
        "Revenue Analytics",
        "Verified KPI calculations (ADR, RevPAR, Occupancy) strictly separated from historical reservation estimates.",
    )

    inv_kpis = compute_inventory_kpis(inventory_df)
    hist_kpis = compute_historical_booking_kpis(df) if df is not None else None

    st.subheader("1. Verified Actual Revenue KPIs (From Logged Hotel Inventory)")
    if inv_kpis["has_valid_inventory"]:
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            render_kpi_card("Occupancy", f"{inv_kpis['occupancy_pct']:.2f}%", "Rooms Sold / Available Room Nights × 100", PALETTE["emerald"])
        with c2:
            adr_val = f"${inv_kpis['adr']:.2f}" if inv_kpis["adr"] is not None else "Not Provided"
            render_kpi_card("Actual ADR", adr_val, "Room Revenue / Rooms Sold", PALETTE["teal"])
        with c3:
            revpar_val = f"${inv_kpis['revpar']:.2f}" if inv_kpis["revpar"] is not None else "Not Provided"
            render_kpi_card("Actual RevPAR", revpar_val, "Room Revenue / Available Room Nights", PALETTE["navy"])
        with c4:
            rev_val = f"${inv_kpis['total_room_revenue']:,.2f}" if inv_kpis["total_room_revenue"] is not None else "Not Provided"
            render_kpi_card("Confirmed Room Revenue", rev_val, f"Across {inv_kpis['entry_count']} inventory entries", PALETTE["amber"])
    else:
        st.warning(
            "**Actual ADR (Revenue/Rooms Sold), RevPAR, and Occupancy are unavailable** because no valid room inventory "
            "records have been logged yet. Visit **Occupancy & Inventory Management** to enter actual capacity and rooms sold."
        )

    st.divider()
    st.subheader("2. Historical Dataset Reservation Estimates (Not Verified Room-Night Revenue)")
    if hist_kpis and hist_kpis["total_bookings"] > 0:
        st.caption(
            "These metrics come directly from the uploaded Hotel Booking Demand CSV (`adr`, `stays_in_*_nights`, `is_canceled`). "
            "Because the CSV lacks actual hotel room capacity and rooms sold, Occupancy and RevPAR are **not** computed here."
        )
        h1, h2, h3 = st.columns(3)
        with h1:
            render_kpi_card("Historical Mean ADR (CSV)", f"${hist_kpis['mean_adr']:.2f}", f"Non-canceled mean: ${hist_kpis['active_mean_adr']:.2f}", PALETTE["blue"])
        with h2:
            render_kpi_card("Est. Booking Value (CSV)", f"${hist_kpis['estimated_booking_value']:,.0f}", "Sum(ADR × Stay Nights) on non-canceled bookings", PALETTE["slate"])
        with h3:
            render_kpi_card("Canceled Value Exposure", f"${float((df[df['is_canceled']==1]['adr'] * df[df['is_canceled']==1]['total_nights'].clip(lower=0)).sum()):,.0f}", "Lost reservation value from cancellations", PALETTE["crimson"])

        if "market_segment" in df.columns:
            seg_rev = (
                df[df["is_canceled"] == 0]
                .groupby("market_segment", as_index=False)
                .agg(
                    active_bookings=("arrival_date", "size"),
                    mean_adr=("adr", "mean"),
                    est_booking_value=("estimated_booking_value", "sum"),
                )
                .sort_values("est_booking_value", ascending=False)
            )
            fig_seg = px.bar(
                seg_rev,
                x="market_segment",
                y="est_booking_value",
                color="mean_adr",
                color_continuous_scale="Blues",
                title=f"Estimated Non-Canceled Booking Value by Market Segment ({hotel_filter})",
                labels={"market_segment": "Market Segment", "est_booking_value": "Est. Booking Value ($)", "mean_adr": "Mean ADR ($)"},
            )
            st.plotly_chart(style_plotly_figure(fig_seg, 350), use_container_width=True)
        elif "hotel" in df.columns:
            hotel_rev = (
                df[df["is_canceled"] == 0]
                .groupby("hotel", as_index=False)
                .agg(
                    active_bookings=("arrival_date", "size"),
                    mean_adr=("adr", "mean"),
                    est_booking_value=("estimated_booking_value", "sum"),
                )
                .sort_values("est_booking_value", ascending=False)
            )
            fig_hotel_rev = px.bar(
                hotel_rev,
                x="hotel",
                y="est_booking_value",
                color="mean_adr",
                color_continuous_scale="Blues",
                title=f"Estimated Non-Canceled Booking Value by Hotel ({hotel_filter})",
                labels={"hotel": "Hotel", "est_booking_value": "Est. Booking Value ($)", "mean_adr": "Mean ADR ($)"},
            )
            st.plotly_chart(style_plotly_figure(fig_hotel_rev, 350), use_container_width=True)
    else:
        st.info("Load a dataset in **Data Management** to view historical reservation estimates.")

    st.divider()
    st.subheader("3. Deterministic Revenue Metrics Calculator")
    with st.container():
        cc1, cc2, cc3 = st.columns(3)
        with cc1:
            in_rev = st.number_input("Room Revenue ($)", min_value=0.0, value=12500.0, step=100.0)
        with cc2:
            in_avail = st.number_input("Available Room Nights", min_value=1, value=150, step=1)
        with cc3:
            in_sold = st.number_input("Rooms Sold", min_value=0, value=110, step=1)

        try:
            calc = calculate_revenue_metrics(in_rev, int(in_sold), int(in_avail))
            r1, r2, r3 = st.columns(3)
            r1.metric("Calculated ADR", f"${calc['adr']:.2f}")
            r2.metric("Calculated RevPAR", f"${calc['revpar']:.2f}")
            r3.metric("Calculated Occupancy", f"{calc['occupancy_pct']:.2f}%")
        except ValueError as exc:
            st.error(f"Invalid Calculator Input: {exc}")
