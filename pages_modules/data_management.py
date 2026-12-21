"""Page 2: Data Management & Validation."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from src.config import DATA_RAW_PATH, PALETTE
from src.data_validation import ValidationReport
from src.ui_theme import render_kpi_card, render_page_header


def render(
    df_clean: Optional[pd.DataFrame],
    report: Optional[ValidationReport],
) -> None:
    render_page_header(
        "Data Management & Quality Audit",
        "Load the default Hotel Booking Demand dataset or upload a compatible CSV with automated schema & anomaly validation.",
    )

    col_up, col_cfg = st.columns([1.3, 1])

    with col_up:
        st.subheader("Dataset Source")
        uploader_key = st.session_state.get("csv_uploader_key", 0)
        uploaded = st.file_uploader(
            "Upload a compatible Hotel Booking CSV",
            type=["csv"],
            key=f"csv_uploader_{uploader_key}",
            help="Must contain hotel, is_canceled, lead_time, stays_in_weekend_nights, stays_in_week_nights, adults, adr, and arrival date columns.",
        )
        if uploaded is not None:
            uploaded_bytes = uploaded.getvalue()
            if (
                uploaded_bytes != st.session_state.get("uploaded_csv_bytes")
                or uploaded.name != st.session_state.get("uploaded_csv_name")
            ):
                st.session_state["uploaded_csv_bytes"] = uploaded_bytes
                st.session_state["uploaded_csv_name"] = uploaded.name
                # Clear cached default-dataset forecast so predictions are never mismatched
                st.session_state["forecast_bundle"] = None
                st.rerun()

        b1, b2 = st.columns(2)
        with b1:
            if st.button("Use Default Dataset (hotels.csv)", use_container_width=True):
                st.session_state.pop("uploaded_csv_bytes", None)
                st.session_state.pop("uploaded_csv_name", None)
                st.session_state.pop("forecast_bundle", None)
                st.session_state["csv_uploader_key"] = uploader_key + 1
                st.rerun()
        with b2:
            active_source = st.session_state.get("uploaded_csv_name", str(DATA_RAW_PATH.name))
            st.caption(f"Active source: `{active_source}`")

    with col_cfg:
        st.subheader("Validation & Cleaning Controls")
        drop_dups = st.checkbox(
            "Drop exact duplicate rows",
            value=st.session_state.get("clean_drop_duplicates", False),
            help="The raw dataset has identical rows that can reflect group/multi-room bookings.",
        )
        rem_neg_adr = st.checkbox(
            "Remove negative ADR (< $0)",
            value=st.session_state.get("clean_remove_neg_adr", True),
        )
        drop_zero_guests = st.checkbox(
            "Remove zero-guest rows (adults + children + babies <= 0)",
            value=st.session_state.get("clean_drop_zero_guests", True),
        )
        cap_adr_val = st.number_input(
            "Cap extreme ADR outliers above ($)",
            min_value=200.0,
            max_value=10000.0,
            value=float(st.session_state.get("clean_cap_adr", 1500.0)),
            step=100.0,
        )
        if st.button("Apply Cleaning Settings", type="primary", use_container_width=True):
            st.session_state["clean_drop_duplicates"] = drop_dups
            st.session_state["clean_remove_neg_adr"] = rem_neg_adr
            st.session_state["clean_drop_zero_guests"] = drop_zero_guests
            st.session_state["clean_cap_adr"] = cap_adr_val
            st.rerun()

    if report is None or df_clean is None:
        st.error("Dataset could not be loaded or failed schema validation.")
        return

    st.divider()
    st.subheader("Validation Audit Summary")

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card("Raw Rows", f"{report.raw_rows:,}", f"{report.raw_columns} columns", PALETTE["navy"])
    with k2:
        render_kpi_card("Validated Rows", f"{report.cleaned_rows:,}", "After configured rules", PALETTE["emerald"])
    with k3:
        render_kpi_card("Exact Duplicates", f"{report.duplicate_rows:,}", "Detected in raw CSV", PALETTE["amber"])
    with k4:
        render_kpi_card("Invalid Dates / ADR<0", f"{report.invalid_dates} / {report.negative_adr_count}", "Dates / negative rates", PALETTE["crimson"])
    with k5:
        render_kpi_card("ADR Outliers (>1000 / IQR)", f"{report.extreme_adr_outliers} / {report.iqr_adr_outliers:,}", f"Zero guests: {report.zero_guest_rows}", PALETTE["blue"])

    if report.warnings:
        st.write("")
        for w in report.warnings:
            st.info(w)

    tab1, tab2, tab3 = st.tabs(["Missing Values & Anomalies", "Column Data Types", "Sample Validated Records"])
    with tab1:
        if report.missing_values:
            miss_df = pd.DataFrame(
                [
                    {
                        "Column": col,
                        "Missing Count": cnt,
                        "Missing (%)": round((cnt / report.raw_rows) * 100.0, 2),
                    }
                    for col, cnt in report.missing_values.items()
                ]
            ).sort_values("Missing Count", ascending=False)
            st.dataframe(miss_df, use_container_width=True, hide_index=True)
        else:
            st.success("No missing values detected in raw dataset.")

        st.markdown(
            f"- **Negative numerical anomalies (lead_time / stays / guests):** {report.negative_numerical_count:,}\n"
            f"- **Zero-guest rows:** {report.zero_guest_rows:,}\n"
            f"- **Zero-stay-night rows:** {report.zero_stay_nights_rows:,}"
        )

    with tab2:
        dtype_df = pd.DataFrame(
            [{"Column": k, "Pandas Dtype": v} for k, v in report.dtype_summary.items()]
        )
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    with tab3:
        st.dataframe(df_clean.head(50), use_container_width=True)
