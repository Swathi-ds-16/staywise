"""Deterministic, data-grounded StayWise AI Copilot (no external LLM required)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd

from src.metrics import compute_historical_booking_kpis, compute_inventory_kpis


@dataclass
class CopilotResponse:
    """Grounded response with explicit data sources checked."""

    answer: str
    sources: List[str] = field(default_factory=list)
    data_available: bool = True


def answer_copilot_question(
    question: str,
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]] = None,
    inventory_df: Optional[pd.DataFrame] = None,
    latest_pricing_df: Optional[pd.DataFrame] = None,
    hotel_filter: str = "All Hotels",
    saved_forecast_df: Optional[pd.DataFrame] = None,
) -> CopilotResponse:
    """Answer user revenue/demand questions strictly from computed dataset & model metrics."""
    q = (question or "").strip().lower()
    if not q:
        return CopilotResponse(
            answer="Please enter a question about room pricing, booking demand, cancellations, forecasts, occupancy, or pricing recommendations.",
            sources=[],
            data_available=True,
        )

    if df is None or df.empty:
        return CopilotResponse(
            answer="No booking dataset is currently loaded. Please load or upload a compatible CSV on the **Data Management** page first.",
            sources=["Dataset Status: Not loaded"],
            data_available=False,
        )

    kpis = compute_historical_booking_kpis(df)
    inv_kpis = compute_inventory_kpis(inventory_df) if inventory_df is not None else {"has_valid_inventory": False}

    # 1. Average room price / ADR questions
    if any(k in q for k in ["average room price", "average price", "adr", "room rate", "mean price", "median price"]):
        lines = [
            f"Based on **{kpis['total_bookings']:,}** validated booking records ({hotel_filter}, {kpis['date_min']} to {kpis['date_max']}):",
            f"- **Mean ADR (all bookings):** ${kpis['mean_adr']:.2f}",
            f"- **Median ADR:** ${kpis['median_adr']:.2f}",
            f"- **Mean ADR (non-canceled bookings):** ${kpis['active_mean_adr']:.2f}",
        ]
        if "hotel" in df.columns and df["hotel"].nunique() > 1:
            by_hotel = df.groupby("hotel")["adr"].mean().round(2).to_dict()
            hotel_str = ", ".join(f"{h}: ${v:.2f}" for h, v in by_hotel.items())
            lines.append(f"- **By Hotel:** {hotel_str}")
        if "reserved_room_type" in df.columns:
            top_rooms = df.groupby("reserved_room_type")["adr"].mean().sort_values(ascending=False).head(4).round(2)
            room_str = ", ".join(f"Type {r}: ${v:.2f}" for r, v in top_rooms.items())
            lines.append(f"- **Top Reserved Room Types by Mean ADR:** {room_str}")
        return CopilotResponse(
            answer="\n".join(lines),
            sources=["Loaded Booking Dataset (ADR column)", f"Filter: {hotel_filter}"],
        )

    # 2. Months with higher / lower booking demand
    if any(k in q for k in ["month", "peak", "season", "busiest", "highest demand", "lowest demand"]):
        monthly = (
            df.groupby(["arrival_month_num", "arrival_month_name"], as_index=False)
            .agg(bookings=("arrival_date", "size"), mean_adr=("adr", "mean"))
            .sort_values("bookings", ascending=False)
        )
        top3 = monthly.head(3)
        bot3 = monthly.tail(3).sort_values("bookings")
        top_str = ", ".join(
            f"**{r['arrival_month_name']}** ({int(r['bookings']):,} bookings, avg ADR ${r['mean_adr']:.2f})"
            for _, r in top3.iterrows()
        )
        bot_str = ", ".join(
            f"**{r['arrival_month_name']}** ({int(r['bookings']):,} bookings, avg ADR ${r['mean_adr']:.2f})"
            for _, r in bot3.iterrows()
        )
        answer = (
            f"Across the loaded dataset ({hotel_filter}, {kpis['date_min']} to {kpis['date_max']}):\n"
            f"- **Highest booking volume months:** {top_str}\n"
            f"- **Lowest booking volume months:** {bot_str}\n\n"
            f"*Note: Monthly totals reflect historical arrival records in the uploaded dataset.*"
        )
        return CopilotResponse(
            answer=answer,
            sources=["Loaded Booking Dataset (arrival_date & adr)", f"Filter: {hotel_filter}"],
        )

    # 3. Cancellation rate questions
    if any(k in q for k in ["cancel", "cancellation"]):
        lines = [
            f"For **{hotel_filter}** ({kpis['total_bookings']:,} total bookings):",
            f"- **Overall Cancellation Rate:** **{kpis['cancellation_rate_pct']:.2f}%** "
            f"({kpis['canceled_bookings']:,} canceled vs {kpis['active_bookings']:,} non-canceled)",
        ]
        if "hotel" in df.columns and df["hotel"].nunique() > 1:
            by_h = (df.groupby("hotel")["is_canceled"].mean() * 100.0).round(2).to_dict()
            lines.append("- **By Hotel:** " + ", ".join(f"{h}: {v:.2f}%" for h, v in by_h.items()))
        if "deposit_type" in df.columns:
            by_dep = (df.groupby("deposit_type")["is_canceled"].mean() * 100.0).round(2).to_dict()
            lines.append("- **By Deposit Type:** " + ", ".join(f"{d}: {v:.2f}%" for d, v in by_dep.items()))
        if "market_segment" in df.columns:
            by_seg = (
                df.groupby("market_segment")["is_canceled"]
                .agg(["count", "mean"])
                .sort_values("count", ascending=False)
                .head(4)
            )
            seg_str = ", ".join(
                f"{idx}: {row['mean'] * 100:.1f}% (n={int(row['count']):,})"
                for idx, row in by_seg.iterrows()
            )
            lines.append(f"- **Top Market Segments:** {seg_str}")
        return CopilotResponse(
            answer="\n".join(lines),
            sources=["Loaded Booking Dataset (is_canceled, deposit_type, market_segment)"],
        )

    # 4. Why recommended price is increasing / decreasing / dynamic pricing
    if any(k in q for k in ["recommend", "price increasing", "price decreasing", "pricing", "why is the"]):
        if latest_pricing_df is None or latest_pricing_df.empty:
            return CopilotResponse(
                answer=(
                    "No pricing recommendations have been generated and saved in SQLite yet. "
                    "Visit the **Dynamic Pricing Engine** page to run and save a pricing recommendation, "
                    "then ask again to inspect its exact rule-based drivers."
                ),
                sources=["SQLite: pricing_recommendations (0 records)"],
                data_available=False,
            )
        selected_recs = latest_pricing_df
        scope_note = ""
        if hotel_filter != "All Hotels" and "hotel_name" in latest_pricing_df.columns:
            matching = latest_pricing_df[latest_pricing_df["hotel_name"] == hotel_filter]
            if not matching.empty:
                selected_recs = matching
            else:
                scope_note = f"\n*(Note: No pricing record saved specifically for {hotel_filter}; showing most recent saved record.)*"
        latest = selected_recs.iloc[0]
        direction = (
            "increasing"
            if float(latest["pct_adjustment"]) > 0
            else ("decreasing" if float(latest["pct_adjustment"]) < 0 else "unchanged")
        )
        occ_text = (
            f"{float(latest['occupancy_pct']):.1f}%"
            if pd.notna(latest["occupancy_pct"])
            else "Not supplied"
        )
        answer = (
            f"Your most recent saved pricing recommendation (**{latest['hotel_name']} – {latest['room_category']}**, "
            f"target date **{latest['target_date']}**) is **{direction}** by **{float(latest['pct_adjustment']):+.1f}%** "
            f"(${float(latest['base_price']):.2f} → **${float(latest['recommended_price']):.2f}**):\n"
            f"- **Strategy:** {latest['strategy']}\n"
            f"- **Demand Level:** {latest['demand_level']} (forecasted: {float(latest['forecasted_demand']):.1f} bookings/day)\n"
            f"- **Occupancy Input:** {occ_text}\n"
            f"- **Recorded Rationale:** {latest['reason']}{scope_note}"
        )
        return CopilotResponse(
            answer=answer,
            sources=["SQLite: pricing_recommendations (latest saved record)"],
        )

    # 5. Occupancy / RevPAR / Inventory questions
    if any(k in q for k in ["occupancy", "revpar", "inventory", "rooms sold", "available rooms"]):
        if not inv_kpis["has_valid_inventory"]:
            return CopilotResponse(
                answer=(
                    "**Actual Occupancy and RevPAR cannot be computed yet** because no valid hotel room inventory "
                    "(total available rooms & rooms sold) has been entered.\n\n"
                    "StayWise AI never assumes reservations equal rooms sold or guesses hotel capacity. "
                    "Please log real room inventory on the **Occupancy & Inventory Management** page."
                ),
                sources=["SQLite: inventory_entries (0 valid records)", "Policy: Never infer inventory from bookings"],
                data_available=False,
            )
        lines = [
            f"From **{inv_kpis['entry_count']}** validated inventory entries in SQLite:",
            f"- **Total Available Room Nights:** {inv_kpis['total_available_room_nights']:,}",
            f"- **Total Rooms Sold:** {inv_kpis['total_rooms_sold']:,}",
            f"- **Calculated Occupancy:** **{inv_kpis['occupancy_pct']:.2f}%**",
        ]
        if inv_kpis["has_revenue_data"]:
            lines.append(f"- **Calculated ADR (Room Revenue / Rooms Sold):** ${inv_kpis['adr']:.2f}")
            lines.append(f"- **Calculated RevPAR (Room Revenue / Available Room Nights):** ${inv_kpis['revpar']:.2f}")
        else:
            lines.append("- **ADR / RevPAR from Inventory:** Room revenue was not provided in the logged entries.")
        return CopilotResponse(
            answer="\n".join(lines),
            sources=["SQLite: inventory_entries"],
        )

    # 6. Forecast & Important Demand Trends
    if any(k in q for k in ["trend", "forecast", "demand", "lead time", "weekend", "model", "feature"]):
        weekday_avg = df[~df["is_weekend_arrival"]].groupby("arrival_date").size().mean()
        weekend_avg = df[df["is_weekend_arrival"]].groupby("arrival_date").size().mean()
        wkend_str = f"{weekend_avg:.1f}" if pd.notna(weekend_avg) else "N/A"
        wkday_str = f"{weekday_avg:.1f}" if pd.notna(weekday_avg) else "N/A"
        lines = [
            f"**Historical Dataset Observed Metrics ({hotel_filter}, {kpis['total_bookings']:,} validated bookings: {kpis['active_bookings']:,} non-canceled, {kpis['canceled_bookings']:,} canceled):**",
            f"- **Weekend vs. Weekday Arrivals (Historical):** Weekend arrival dates average **{wkend_str}** bookings/day vs. **{wkday_str}** on weekdays.",
            f"- **Average Lead Time (Historical):** **{kpis['avg_lead_time']:.1f} days** (average stay length: **{kpis['avg_stay_nights']:.2f} nights**).",
        ]
        if forecast_bundle is not None:
            m_name = forecast_bundle["chosen_model_name"]
            t_m = forecast_bundle["chosen_test_metrics"]
            f7 = forecast_bundle["forecast_7d"]
            f30 = forecast_bundle.get("forecast_30d")
            fc_scope = forecast_bundle.get("hotel_filter", "All Hotels")
            fc_target = "Non-canceled arrivals only" if forecast_bundle.get("exclude_canceled") else "Total arrivals (including canceled)"
            top_feats = forecast_bundle["permutation_importance_df"].head(3)["feature"].tolist()
            f30_note = (
                f" (30-day avg **{f30['predicted_bookings'].mean():.2f}** bookings/day)"
                if f30 is not None and not f30.empty
                else ""
            )
            lines.extend(
                [
                    f"- **Active / Saved Forecast Model (Joblib | {m_name} | Scope: {fc_scope} | Target: {fc_target}):** "
                    f"Test MAE = **{t_m['MAE']}**, RMSE = **{t_m['RMSE']}**, WAPE = **{t_m['WAPE (%)']}%**, sMAPE = **{t_m['sMAPE (%)']}%**.",
                    f"- **Top Model Drivers (Permutation Importance):** {', '.join(top_feats)}.",
                    f"- **Next 7-Day Historical-Pattern Forecast ({fc_target}):** Avg **{f7['predicted_bookings'].mean():.1f}** bookings/day (range {f7['predicted_bookings'].min():.1f}–{f7['predicted_bookings'].max():.1f}){f30_note}.",
                ]
            )
            if fc_scope != hotel_filter:
                lines.append(
                    f"- **Scope Notice:** Sidebar scope is `{hotel_filter}`, whereas the loaded forecast model was trained on `{fc_scope}`."
                )
            lines.append(
                "*(Disclaimer: Historical counts above reflect cleaned CSV arrivals; forecasts are recursive historical-pattern estimates, not live pickup snapshots.)*"
            )
            sources = ["Loaded Booking Dataset", f"Saved Forecaster ({m_name}, {fc_scope}, {fc_target})"]
        else:
            lines.append("- **Forecast Model:** No trained model loaded yet. Train one on the **Demand Forecasting** page to view model metrics and forward estimates.")
            sources = ["Loaded Booking Dataset"]

        if saved_forecast_df is not None and not saved_forecast_df.empty:
            fc_rows = saved_forecast_df
            if hotel_filter != "All Hotels" and "hotel_filter" in fc_rows.columns:
                matched_fc = fc_rows[fc_rows["hotel_filter"] == hotel_filter]
                if not matched_fc.empty:
                    fc_rows = matched_fc
            latest_run_id = fc_rows.iloc[0]["run_id"]
            latest_run = fc_rows[fc_rows["run_id"] == latest_run_id]
            lines.append(
                f"- **Latest Saved Forecast Run in SQLite (`run_id={latest_run_id}`):** "
                f"{latest_run.iloc[0]['model_name']} ({latest_run.iloc[0]['hotel_filter']}, "
                f"{int(latest_run.iloc[0]['horizon_days'])}-day horizon, avg **{latest_run['predicted_bookings'].mean():.1f}** bookings/day, saved `{latest_run.iloc[0]['created_at']}`)."
            )
            sources.append(f"SQLite: forecast_records (run_id={latest_run_id})")

        return CopilotResponse(answer="\n".join(lines), sources=sources)

    # Fallback summary grounded strictly in dataset
    return CopilotResponse(
        answer=(
            f"I can answer data-grounded questions on the loaded dataset (**{kpis['total_bookings']:,}** bookings, "
            f"mean ADR **${kpis['mean_adr']:.2f}**, cancellation rate **{kpis['cancellation_rate_pct']:.2f}%**).\n\n"
            "Try asking:\n"
            "- *What is the average room price?*\n"
            "- *Which months have higher booking demand?*\n"
            "- *What is the cancellation rate?*\n"
            "- *Why is the recommended price increasing?*\n"
            "- *What are the important demand trends?*\n"
            "- *What is our current occupancy and RevPAR?*"
        ),
        sources=["Loaded Booking Dataset Summary"],
    )
