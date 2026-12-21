"""Page 9: Revenue Scenario Simulator."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE
from src.metrics import simulate_revenue_scenario
from src.ui_theme import render_kpi_card, render_page_header, style_plotly_figure


def render() -> None:
    render_page_header(
        "Revenue Scenario Simulator",
        "Interactive what-if modeling using explicit user assumptions. Simulated outputs are never actual business performance.",
    )

    st.warning(
        "**Simulation Disclaimer:** Every figure on this page is a **hypothetical projection** calculated from your "
        "manual inputs (price, occupancy assumption, room count, horizon days). Never report simulated uplift as actual realized revenue."
    )

    c_in, c_out = st.columns([1, 1.35])

    with c_in:
        st.subheader("Scenario Assumptions")
        room_price = st.slider("Assumed Room Price ($)", min_value=30.0, max_value=500.0, value=125.0, step=5.0)
        expected_occ = st.slider("Assumed Occupancy (%)", min_value=5.0, max_value=100.0, value=72.0, step=1.0)
        available_rooms = st.number_input("Available Rooms per Day", min_value=1, max_value=5000, value=100, step=5)
        num_days = st.number_input("Simulation Horizon (Days)", min_value=1, max_value=365, value=30, step=1)

        st.markdown("**Baseline Comparison (Optional)**")
        base_price = st.number_input("Baseline Price ($)", min_value=10.0, max_value=500.0, value=110.0, step=5.0)
        base_occ = st.slider("Baseline Occupancy (%)", min_value=5.0, max_value=100.0, value=70.0, step=1.0)

    with c_out:
        st.subheader("Simulated Results (Assumptions Only)")
        sim = simulate_revenue_scenario(
            room_price=room_price,
            expected_occupancy_pct=expected_occ,
            available_rooms=int(available_rooms),
            num_days=int(num_days),
            baseline_room_price=base_price,
            baseline_occupancy_pct=base_occ,
        )

        k1, k2, k3 = st.columns(3)
        with k1:
            render_kpi_card(
                "Simulated Revenue",
                f"${sim['simulated_revenue']:,.2f}",
                f"vs Baseline: {sim['simulated_revenue_delta']:+,.2f} ({sim['simulated_revenue_delta_pct']:+.1f}%)",
                PALETTE["blue"],
            )
        with k2:
            render_kpi_card(
                "Simulated RevPAR",
                f"${sim['simulated_revpar']:.2f}",
                f"{sim['available_room_nights']:,} available room nights",
                PALETTE["teal"],
            )
        with k3:
            render_kpi_card(
                "Simulated Room Nights Sold",
                f"{sim['simulated_rooms_sold']:,.1f}",
                f"Assumed occupancy: {sim['expected_occupancy_pct']:.1f}%",
                PALETTE["amber"],
            )

        # Sensitivity Heatmap / Curve
        occ_grid = np.arange(40, 101, 5)
        price_factors = [0.85, 1.0, 1.15]
        fig_sens = go.Figure()
        for factor, label, color in zip(
            price_factors,
            [f"-15% (${room_price*0.85:.0f})", f"Selected (${room_price:.0f})", f"+15% (${room_price*1.15:.0f})"],
            ["#94A3B8", PALETTE["navy"], PALETTE["teal"]],
        ):
            revs = [
                simulate_revenue_scenario(room_price * factor, float(o), int(available_rooms), int(num_days))["simulated_revenue"]
                for o in occ_grid
            ]
            fig_sens.add_trace(
                go.Scatter(x=occ_grid, y=revs, name=label, mode="lines+markers", line=dict(color=color, width=2.3))
            )
        fig_sens.update_layout(
            title="Simulated Revenue Sensitivity Across Assumed Occupancy & Price Levels",
            xaxis_title="Assumed Occupancy (%)",
            yaxis_title="Simulated Revenue ($)",
        )
        st.plotly_chart(style_plotly_figure(fig_sens, 360), use_container_width=True)
