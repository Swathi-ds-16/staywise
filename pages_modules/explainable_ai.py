"""Page 7: Explainable AI."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PALETTE
from src.database import get_pricing_recommendations
from src.ui_theme import render_page_header, style_plotly_figure


def render(
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]],
    hotel_filter: str,
) -> None:
    render_page_header(
        "Explainable AI & Decision Transparency",
        "Inspect forecasting feature importance, permutation impact on held-out data, pricing logic, and historical demand drivers.",
    )

    tab_fi, tab_price, tab_trend = st.tabs(
        ["Model Feature & Permutation Importance", "Pricing Decision Explanation", "Demand Trend Drivers"]
    )

    with tab_fi:
        if forecast_bundle is None:
            st.info("Train a demand forecasting model on the **Demand Forecasting** page to inspect feature & permutation importance.")
        else:
            st.markdown(
                f"Active Model: **{forecast_bundle['chosen_model_name']}** (`{forecast_bundle['hotel_filter']}`) — "
                "Permutation importance measures how much Test MAE worsens when each feature is randomly shuffled."
            )
            c1, c2 = st.columns(2)
            with c1:
                perm_df = forecast_bundle["permutation_importance_df"].head(12).sort_values("importance_mae_impact")
                fig_perm = px.bar(
                    perm_df,
                    x="importance_mae_impact",
                    y="feature",
                    orientation="h",
                    error_x="importance_std",
                    title="Top 12 Features by Test-Set Permutation Importance (MAE Impact)",
                    color_discrete_sequence=[PALETTE["teal"]],
                    labels={"importance_mae_impact": "MAE Increase When Shuffled", "feature": "Feature"},
                )
                st.plotly_chart(style_plotly_figure(fig_perm, 420), use_container_width=True)

            with c2:
                rf_df = forecast_bundle["rf_importance_df"].head(12).sort_values("rf_importance")
                fig_rf = px.bar(
                    rf_df,
                    x="rf_importance",
                    y="feature",
                    orientation="h",
                    title="Top 12 Features by RandomForest Split Importance",
                    color_discrete_sequence=[PALETTE["navy"]],
                    labels={"rf_importance": "Normalized Impurity Reduction", "feature": "Feature"},
                )
                st.plotly_chart(style_plotly_figure(fig_rf, 420), use_container_width=True)

    with tab_price:
        recs = get_pricing_recommendations(limit=10)
        if recs.empty:
            st.info("No saved pricing recommendations yet. Generate and save one on the **Dynamic Pricing Engine** page.")
        else:
            latest = recs.iloc[0]
            st.subheader("Latest Saved Pricing Recommendation Breakdown")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Base Price", f"${float(latest['base_price']):.2f}")
            c2.metric("Recommended Price", f"${float(latest['recommended_price']):.2f}", f"{float(latest['pct_adjustment']):+.1f}%")
            c3.metric("Demand Level", str(latest["demand_level"]))
            c4.metric("Strategy", str(latest["strategy"]))
            st.success(f"**Explanation:** {latest['reason']}")
            st.dataframe(recs[["target_date", "hotel_name", "room_category", "base_price", "recommended_price", "pct_adjustment", "strategy", "demand_level", "reason"]], use_container_width=True, hide_index=True)

    with tab_trend:
        if df is None or df.empty:
            st.warning("Load a dataset in **Data Management** to analyze demand drivers.")
        else:
            daily = df.groupby(["arrival_date", "is_weekend_arrival"], as_index=False).size()
            daily.columns = ["arrival_date", "is_weekend_arrival", "bookings"]
            wkday = daily[~daily["is_weekend_arrival"]]["bookings"].mean()
            wkend = daily[daily["is_weekend_arrival"]]["bookings"].mean()
            wkday_str = f"{wkday:.1f}" if pd.notna(wkday) else "N/A"
            wkend_str = f"{wkend:.1f}" if pd.notna(wkend) else "N/A"
            monthly = df.groupby("arrival_month_name")["arrival_date"].size().sort_values(ascending=False)

            st.markdown(
                f"### Observed Historical Demand Patterns ({hotel_filter})\n"
                f"- **Peak Arrival Months:** {', '.join(monthly.head(3).index.tolist())} "
                f"(top month: {monthly.index[0]} with {int(monthly.iloc[0]):,} bookings)\n"
                f"- **Lowest Arrival Months:** {', '.join(monthly.tail(3).index.tolist())}\n"
                f"- **Day-of-Week Effect:** Weekend arrival dates average **{wkend_str}** bookings/day vs. **{wkday_str}** on weekdays\n"
                f"- **Autocorrelation Structure:** Lag-7 (`lag_7`) and 7/14-day rolling means capture recurring weekly arrival rhythms."
            )
