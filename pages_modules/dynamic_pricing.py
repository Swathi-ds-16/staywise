"""Page 6: Dynamic Pricing Engine."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.config import PALETTE, PRICING_STRATEGIES
from src.database import (
    get_pricing_recommendations,
    get_user_settings,
    save_pricing_recommendation,
)
from src.metrics import compute_historical_booking_kpis, compute_inventory_kpis
from src.pricing import compute_dynamic_price
from src.ui_theme import render_kpi_card, render_page_header


def render(
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]],
    inventory_df: pd.DataFrame,
    hotel_filter: str,
) -> None:
    render_page_header(
        "Dynamic Pricing Engine",
        "Transparent, rule-based pricing recommendations grounded in forecasted demand, configured guardrails, and optional verified occupancy.",
    )

    st.info(
        "**Methodology Guardrail:** Recommendations use deterministic business rules and configured guardrails. "
        "StayWise AI does **not** claim prices are mathematically optimal and does **not** fabricate competitor rates or local events."
    )

    settings = get_user_settings()
    hist_kpis = compute_historical_booking_kpis(df) if df is not None else {"mean_adr": 100.0}
    inv_kpis = compute_inventory_kpis(inventory_df)

    default_base = float(settings.get("base_room_rate", hist_kpis.get("mean_adr", 110.0) or 110.0))
    default_min = float(settings.get("min_room_rate", 55.0))
    default_max = float(settings.get("max_room_rate", 280.0))
    default_strat = settings.get("default_strategy", "Balanced")
    if default_strat not in PRICING_STRATEGIES:
        default_strat = "Balanced"

    default_hist_demand = (
        float(forecast_bundle["historical_daily_avg"])
        if forecast_bundle is not None
        else (round(len(df) / max(1, df["arrival_date"].nunique()), 1) if df is not None and not df.empty else 100.0)
    )
    default_fc_demand = (
        float(forecast_bundle["forecast_7d"]["predicted_bookings"].iloc[0])
        if forecast_bundle is not None
        else default_hist_demand
    )

    col_in, col_out = st.columns([1.05, 1.25])

    with col_in:
        st.subheader("Pricing Inputs & Guardrails")
        target_date = st.date_input("Target Arrival Date", value=date.today() + timedelta(days=1))
        dataset_hotels = (
            sorted(df["hotel"].dropna().unique().tolist())
            if df is not None and not df.empty and "hotel" in df.columns
            else ["City Hotel", "Resort Hotel"]
        )
        hotel_prop = st.selectbox(
            "Target Hotel",
            dataset_hotels if hotel_filter == "All Hotels" else [hotel_filter],
        )
        room_category = st.selectbox(
            "Room Category",
            ["Standard Room (A)", "Deluxe Room (D)", "Suite (C/E)", "Executive (F/G)"],
        )
        base_rate = st.number_input("Configured Base Room Rate ($)", min_value=10.0, max_value=5000.0, value=default_base, step=5.0)
        c_p1, c_p2 = st.columns(2)
        with c_p1:
            min_price = st.number_input("Minimum Price Floor ($)", min_value=5.0, max_value=4000.0, value=default_min, step=5.0)
        with c_p2:
            max_price = st.number_input("Maximum Price Ceiling ($)", min_value=10.0, max_value=10000.0, value=max(default_max, default_min + 20), step=5.0)

        c_d1, c_d2 = st.columns(2)
        with c_d1:
            fc_demand = st.number_input(
                "Forecasted Daily Demand (bookings)",
                min_value=0.0,
                max_value=5000.0,
                value=default_fc_demand,
                step=1.0,
                help="Defaults to next-day ML forecast when trained.",
            )
        with c_d2:
            hist_demand = st.number_input(
                "Historical Avg Daily Demand",
                min_value=1.0,
                max_value=5000.0,
                value=max(1.0, default_hist_demand),
                step=1.0,
            )

        strategy = st.selectbox(
            "Pricing Strategy",
            list(PRICING_STRATEGIES.keys()),
            index=list(PRICING_STRATEGIES.keys()).index(default_strat),
        )
        st.caption(PRICING_STRATEGIES[strategy]["description"])

        max_adj_pct = st.slider(
            "Maximum Price Adjustment Limit (±%)",
            min_value=5.0,
            max_value=50.0,
            value=float(PRICING_STRATEGIES[strategy]["default_max_adj_pct"]),
            step=1.0,
        )

        use_inv_occ = False
        occ_input: Optional[float] = None
        if inv_kpis["has_valid_inventory"]:
            use_inv_occ = st.checkbox(
                f"Apply verified inventory occupancy ({inv_kpis['occupancy_pct']:.1f}%)",
                value=True,
            )
            if use_inv_occ:
                occ_input = st.slider(
                    "Actual Occupancy (%)",
                    min_value=0.0,
                    max_value=100.0,
                    value=float(inv_kpis["occupancy_pct"]),
                    step=0.5,
                )
        else:
            st.caption("Occupancy modifier disabled: no valid inventory logged in SQLite.")

    with col_out:
        st.subheader("Pricing Recommendation Output")
        try:
            rec = compute_dynamic_price(
                base_rate=base_rate,
                forecasted_demand=fc_demand,
                historical_avg_demand=hist_demand,
                strategy=strategy,
                min_price=min_price,
                max_price=max_price,
                actual_occupancy_pct=occ_input,
                max_adjustment_pct=max_adj_pct,
            )

            k1, k2, k3 = st.columns(3)
            with k1:
                render_kpi_card("Base Rate", f"${rec.base_price:.2f}", room_category, PALETTE["navy"])
            with k2:
                accent = PALETTE["emerald"] if rec.pct_adjustment >= 0 else PALETTE["amber"]
                render_kpi_card(
                    "Recommended Price",
                    f"${rec.recommended_price:.2f}",
                    f"Bounds: ${rec.min_price:.0f}–${rec.max_price:.0f}",
                    accent,
                )
            with k3:
                render_kpi_card(
                    "Adjustment",
                    f"{rec.pct_adjustment:+.1f}%",
                    f"Demand: {rec.demand_level} | {rec.strategy}",
                    PALETTE["teal"],
                )

            st.write("")
            st.success(f"**Decision Rationale:** {rec.reason}")

            with st.expander("Step-by-Step Rule Audit Trail", expanded=True):
                for idx, step_txt in enumerate(rec.rule_steps, start=1):
                    st.markdown(f"{idx}. {step_txt}")

            if st.button("Save Recommendation to SQLite", type="primary", use_container_width=True):
                rec_id = save_pricing_recommendation(
                    target_date=target_date.strftime("%Y-%m-%d"),
                    hotel_name=hotel_prop,
                    room_category=room_category,
                    base_price=rec.base_price,
                    recommended_price=rec.recommended_price,
                    pct_adjustment=rec.pct_adjustment,
                    strategy=rec.strategy,
                    demand_level=rec.demand_level,
                    forecasted_demand=rec.forecasted_demand,
                    occupancy_pct=rec.occupancy_pct,
                    reason=rec.reason,
                )
                st.success(f"Saved recommendation #{rec_id} to SQLite.")
        except ValueError as exc:
            st.error(f"Invalid pricing configuration: {exc}")

    st.divider()
    st.subheader("Saved Pricing Recommendations Log")
    recs_df = get_pricing_recommendations(limit=50)
    if not recs_df.empty:
        st.dataframe(recs_df, use_container_width=True, hide_index=True)
    else:
        st.caption("No saved pricing recommendations yet.")
