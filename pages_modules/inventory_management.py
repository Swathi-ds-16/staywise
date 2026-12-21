"""Page 5: Occupancy and Inventory Management."""

from __future__ import annotations

from datetime import date
import sqlite3

import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import PALETTE
from src.database import add_inventory_entry, delete_inventory_entry, get_inventory_entries
from src.metrics import aggregate_inventory_chart_data, compute_inventory_kpis
from src.ui_theme import render_kpi_card, render_page_header, style_plotly_figure


def render(hotel_filter: str) -> pd.DataFrame:
    render_page_header(
        "Occupancy & Inventory Management",
        "Log verified hotel capacity and rooms sold. Occupancy is calculated strictly from valid user-supplied inventory.",
    )

    st.info(
        "**Zero-Assumption Rule:** StayWise AI never infers real hotel room counts or occupancy from historical booking records. "
        "Occupancy = `rooms_sold / available_room_nights × 100` is computed only from valid records logged below."
    )

    c_form, c_kpi = st.columns([1.15, 1])

    with c_form:
        st.subheader("Add Daily Room Inventory Record")
        with st.form("inventory_entry_form", clear_on_submit=False):
            entry_date = st.date_input("Date", value=date.today())
            hotel_name = st.selectbox(
                "Hotel Property",
                ["City Hotel", "Resort Hotel", "Other Property"],
                index=0 if hotel_filter != "Resort Hotel" else 1,
            )
            room_category = st.selectbox(
                "Room Category",
                ["Standard Room (A)", "Deluxe Room (D)", "Suite (C/E)", "Executive (F/G)", "All Categories"],
            )
            col_r1, col_r2 = st.columns(2)
            with col_r1:
                total_rooms = st.number_input("Total Available Rooms", min_value=1, max_value=5000, value=120, step=1)
            with col_r2:
                rooms_sold = st.number_input("Rooms Sold", min_value=0, max_value=5000, value=84, step=1)

            include_rev = st.checkbox("Include confirmed Room Revenue ($) for ADR/RevPAR", value=True)
            room_revenue = st.number_input(
                "Confirmed Room Revenue ($)",
                min_value=0.0,
                max_value=1_000_000.0,
                value=9240.0,
                step=50.0,
                disabled=not include_rev,
            )
            notes = st.text_input("Notes (optional)", placeholder="e.g., Weekend group block")
            replace_existing = st.checkbox(
                "Overwrite existing record if same date, hotel & room category already exists",
                value=False,
            )
            submitted = st.form_submit_button("Save Inventory Record", type="primary", use_container_width=True)

            if submitted:
                try:
                    saved_id = add_inventory_entry(
                        entry_date=entry_date.strftime("%Y-%m-%d"),
                        hotel_name=hotel_name,
                        room_category=room_category,
                        total_rooms=int(total_rooms),
                        rooms_sold=int(rooms_sold),
                        room_revenue=float(room_revenue) if include_rev else None,
                        notes=notes,
                        replace_existing=replace_existing,
                    )
                    action_word = "updated" if replace_existing else "saved"
                    st.success(f"Inventory record #{saved_id} validated and {action_word} in SQLite.")
                except sqlite3.IntegrityError:
                    st.error(
                        "An inventory record already exists for this date, hotel, and room category. "
                        "Please edit the existing record instead."
                    )
                except ValueError as exc:
                    st.error(f"Validation Error: {exc}")

    inv_df = get_inventory_entries(hotel_filter)
    inv_kpis = compute_inventory_kpis(inv_df)

    with c_kpi:
        st.subheader("Verified Inventory Summary")
        if inv_kpis["has_valid_inventory"]:
            r1, r2 = st.columns(2)
            with r1:
                render_kpi_card(
                    "Verified Occupancy",
                    f"{inv_kpis['occupancy_pct']:.2f}%",
                    f"{inv_kpis['total_rooms_sold']:,} / {inv_kpis['total_available_room_nights']:,} rooms",
                    PALETTE["emerald"],
                )
            with r2:
                render_kpi_card(
                    "Logged Records",
                    f"{inv_kpis['entry_count']}",
                    f"Filter: {hotel_filter}",
                    PALETTE["navy"],
                )
            st.write("")
            r3, r4 = st.columns(2)
            with r3:
                adr_str = f"${inv_kpis['adr']:.2f}" if inv_kpis["adr"] is not None else "N/A"
                render_kpi_card("Verified ADR", adr_str, "Room Revenue / Rooms Sold", PALETTE["teal"])
            with r4:
                revpar_str = f"${inv_kpis['revpar']:.2f}" if inv_kpis["revpar"] is not None else "N/A"
                render_kpi_card("Verified RevPAR", revpar_str, "Room Revenue / Available Room Nights", PALETTE["amber"])
        else:
            st.warning("No valid inventory entries logged yet for this selection. Add an entry on the left to compute Occupancy, ADR, and RevPAR.")

    st.divider()
    st.subheader("Stored Inventory Records (SQLite)")
    if not inv_df.empty:
        disp = inv_df.copy()
        disp["occupancy_pct"] = ((disp["rooms_sold"] / disp["total_rooms"]) * 100.0).round(2)

        dup_groups = disp[disp.duplicated(subset=["entry_date", "hotel_name", "room_category"], keep=False)]
        if not dup_groups.empty:
            dup_ids = ", ".join(f"#{int(i)}" for i in dup_groups["id"].tolist())
            st.warning(
                f"Duplicate records detected for the same date, hotel, and room category (IDs: {dup_ids}). "
                "Existing records are preserved; the chart below aggregates using room-weighted occupancy "
                "(`sum(rooms_sold) / sum(total_rooms) × 100`) instead of summing percentages. "
                "You can manually delete unwanted duplicate IDs below."
            )

        st.dataframe(disp, use_container_width=True, hide_index=True)

        chart_df = aggregate_inventory_chart_data(disp)
        if not chart_df.empty:
            fig_occ = px.bar(
                chart_df,
                x="entry_date",
                y="occupancy_pct",
                color="room_category",
                barmode="group",
                hover_data=["rooms_sold", "total_rooms"],
                title="Logged Occupancy (%) by Date & Room Category",
                labels={"entry_date": "Date", "occupancy_pct": "Occupancy (%)"},
            )
            fig_occ.update_yaxes(range=[0, 105])
            st.plotly_chart(style_plotly_figure(fig_occ, 320), use_container_width=True)

        del_id = st.selectbox("Delete Entry by ID", disp["id"].tolist())
        if st.button("Delete Selected Inventory Entry"):
            delete_inventory_entry(int(del_id))
            st.success(f"Deleted inventory entry #{int(del_id)}.")
            st.rerun()
    else:
        st.caption("No records in `inventory_entries` table yet.")

    return inv_df
