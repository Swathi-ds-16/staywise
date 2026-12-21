"""Page 3: Exploratory Data Analysis."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PALETTE
from src.ui_theme import render_page_header, style_plotly_figure


def render(df: Optional[pd.DataFrame], hotel_filter: str) -> None:
    render_page_header(
        "Exploratory Data Analysis",
        f"Interactive distributions of ADR, seasonality, lead time, guest composition, and cancellation patterns ({hotel_filter}).",
    )

    if df is None or df.empty:
        st.warning("Load a dataset in **Data Management** to explore patterns.")
        return

    tab_season, tab_adr, tab_cancel, tab_geo = st.tabs(
        ["Seasonality & Weekly Pattern", "ADR Analysis", "Cancellation Drivers", "Channels & Guest Mix"]
    )

    with tab_season:
        month_order = [
            "January", "February", "March", "April", "May", "June",
            "July", "August", "September", "October", "November", "December",
        ]
        m_df = (
            df.groupby("arrival_month_name", as_index=False)
            .agg(bookings=("arrival_date", "size"), mean_adr=("adr", "mean"))
        )
        m_df["arrival_month_name"] = pd.Categorical(m_df["arrival_month_name"], categories=month_order, ordered=True)
        m_df = m_df.sort_values("arrival_month_name")

        c1, c2 = st.columns(2)
        with c1:
            fig_m = px.bar(
                m_df,
                x="arrival_month_name",
                y="bookings",
                color="mean_adr",
                color_continuous_scale="Teal",
                title="Booking Volume by Arrival Month (Colored by Mean ADR)",
                labels={"arrival_month_name": "Month", "bookings": "Bookings", "mean_adr": "Mean ADR ($)"},
            )
            st.plotly_chart(style_plotly_figure(fig_m, 370), use_container_width=True)

        with c2:
            dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
            d_df = (
                df.groupby("arrival_day_of_week", as_index=False)
                .agg(bookings=("arrival_date", "size"), mean_adr=("adr", "mean"))
            )
            d_df["arrival_day_of_week"] = pd.Categorical(d_df["arrival_day_of_week"], categories=dow_order, ordered=True)
            d_df = d_df.sort_values("arrival_day_of_week")
            fig_dow = px.bar(
                d_df,
                x="arrival_day_of_week",
                y="bookings",
                title="Arrival Demand by Day of Week",
                color_discrete_sequence=[PALETTE["navy"]],
                labels={"arrival_day_of_week": "Day of Week", "bookings": "Bookings"},
            )
            st.plotly_chart(style_plotly_figure(fig_dow, 370), use_container_width=True)

    with tab_adr:
        c1, c2 = st.columns(2)
        with c1:
            # Sample safely for responsive browser rendering on 12GB laptop
            plot_df = df.sample(n=min(15000, len(df)), random_state=42)
            fig_hist = px.histogram(
                plot_df,
                x="adr",
                color="hotel" if "hotel" in plot_df.columns else None,
                nbins=50,
                barmode="overlay",
                title="ADR Distribution (Sampled up to 15k records for speed)",
                color_discrete_sequence=[PALETTE["navy"], PALETTE["teal"]],
                labels={"adr": "Average Daily Rate ($)"},
            )
            st.plotly_chart(style_plotly_figure(fig_hist, 370), use_container_width=True)

        with c2:
            if "reserved_room_type" in df.columns:
                room_df = (
                    df.groupby("reserved_room_type", as_index=False)
                    .agg(mean_adr=("adr", "mean"), bookings=("adr", "size"))
                    .sort_values("mean_adr", ascending=False)
                )
                fig_room = px.bar(
                    room_df,
                    x="reserved_room_type",
                    y="mean_adr",
                    text=room_df["bookings"].map(lambda n: f"n={n:,}"),
                    title="Mean ADR by Reserved Room Type",
                    color_discrete_sequence=[PALETTE["amber"]],
                    labels={"reserved_room_type": "Reserved Room Type", "mean_adr": "Mean ADR ($)"},
                )
                fig_room.update_traces(textposition="outside")
                st.plotly_chart(style_plotly_figure(fig_room, 370), use_container_width=True)

    with tab_cancel:
        c1, c2 = st.columns(2)
        with c1:
            if "deposit_type" in df.columns:
                dep_df = (
                    df.groupby("deposit_type", as_index=False)
                    .agg(
                        bookings=("is_canceled", "size"),
                        cancel_rate=("is_canceled", lambda s: round(s.mean() * 100.0, 2)),
                    )
                )
                fig_dep = px.bar(
                    dep_df,
                    x="deposit_type",
                    y="cancel_rate",
                    text=dep_df["cancel_rate"].map(lambda x: f"{x:.1f}%"),
                    title="Cancellation Rate (%) by Deposit Type",
                    color_discrete_sequence=[PALETTE["crimson"]],
                    labels={"deposit_type": "Deposit Type", "cancel_rate": "Cancellation Rate (%)"},
                )
                fig_dep.update_traces(textposition="outside")
                st.plotly_chart(style_plotly_figure(fig_dep, 370), use_container_width=True)

        with c2:
            lead_bins = pd.cut(
                df["lead_time"],
                bins=[-1, 7, 30, 90, 180, float("inf")],
                labels=["0-7d", "8-30d", "31-90d", "91-180d", "180+d"],
            )
            lt_df = (
                df.assign(lead_bucket=lead_bins)
                .groupby("lead_bucket", observed=False, as_index=False)
                .agg(
                    bookings=("is_canceled", "size"),
                    cancel_rate=("is_canceled", lambda s: round(s.mean() * 100.0, 2)),
                )
            )
            fig_lt = px.line(
                lt_df,
                x="lead_bucket",
                y="cancel_rate",
                markers=True,
                title="Cancellation Rate (%) by Booking Lead Time Bucket",
                labels={"lead_bucket": "Lead Time Bucket", "cancel_rate": "Cancellation Rate (%)"},
            )
            fig_lt.update_traces(line=dict(color=PALETTE["navy"], width=3))
            st.plotly_chart(style_plotly_figure(fig_lt, 370), use_container_width=True)

    with tab_geo:
        c1, c2 = st.columns(2)
        with c1:
            if "country" in df.columns:
                top_c = (
                    df[df["country"] != "Unknown"]["country"]
                    .value_counts()
                    .head(10)
                    .reset_index()
                )
                top_c.columns = ["country", "bookings"]
                fig_c = px.bar(
                    top_c.sort_values("bookings"),
                    x="bookings",
                    y="country",
                    orientation="h",
                    title="Top 10 Guest Origin Countries",
                    color_discrete_sequence=[PALETTE["teal"]],
                    labels={"country": "Country Code", "bookings": "Bookings"},
                )
                st.plotly_chart(style_plotly_figure(fig_c, 370), use_container_width=True)

        with c2:
            if "customer_type" in df.columns:
                cust = df["customer_type"].value_counts().reset_index()
                cust.columns = ["customer_type", "bookings"]
                fig_cust = px.pie(
                    cust,
                    names="customer_type",
                    values="bookings",
                    hole=0.45,
                    title="Bookings Share by Customer Type",
                    color_discrete_sequence=[PALETTE["navy"], PALETTE["teal"], PALETTE["amber"], PALETTE["blue"]],
                )
                st.plotly_chart(style_plotly_figure(fig_cust, 370), use_container_width=True)
