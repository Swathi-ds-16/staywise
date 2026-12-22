"""StayWise AI – Intelligent Hotel Revenue Optimization Platform (Main Entry Point)."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Optional, Tuple

import pandas as pd
import streamlit as st

from pages_modules import (
    copilot_page,
    data_management,
    demand_forecasting,
    dynamic_pricing,
    eda,
    executive_dashboard,
    explainable_ai,
    inventory_management,
    reports,
    revenue_analytics,
    scenario_simulator,
)
from src.config import APP_NAME, APP_SUBTITLE, DATA_RAW_PATH, MODEL_PATH
from src.data_validation import ValidationReport, load_csv_from_path, validate_and_clean_bookings
from src.database import get_inventory_entries, init_db
from src.forecasting import load_saved_forecaster
from src.ui_theme import inject_custom_css

st.set_page_config(
    page_title=f"{APP_NAME} | Hotel Revenue Optimization",
    page_icon="🏨",
    layout="wide",
    initial_sidebar_state="expanded",
)

PAGES = [
    "Executive Dashboard",
    "Data Management",
    "Exploratory Data Analysis",
    "Demand Forecasting",
    "Occupancy and Inventory Management",
    "Dynamic Pricing Engine",
    "Explainable AI",
    "Revenue Analytics",
    "Revenue Scenario Simulator",
    "StayWise AI Copilot",
    "Reports",
]


@st.cache_data(show_spinner=False)
def _load_and_validate_cached(
    csv_bytes: Optional[bytes],
    default_path_str: str,
    drop_duplicates: bool,
    remove_neg_adr: bool,
    cap_extreme_adr: float,
    drop_zero_guests: bool,
) -> Tuple[Optional[pd.DataFrame], Optional[ValidationReport], Optional[str]]:
    """Cached CSV ingestion & cleaning so repeated page switches stay instant."""
    try:
        if csv_bytes is not None:
            raw_df = pd.read_csv(io.BytesIO(csv_bytes))
        else:
            raw_df = load_csv_from_path(DATA_RAW_PATH)
        clean_df, report = validate_and_clean_bookings(
            raw_df,
            drop_duplicates=drop_duplicates,
            remove_negative_adr=remove_neg_adr,
            cap_extreme_adr=cap_extreme_adr,
            drop_zero_guests=drop_zero_guests,
        )
        return clean_df, report, None
    except Exception as exc:
        return None, None, str(exc)


@st.cache_resource(show_spinner=False)
def _load_persisted_model(model_path_str: str, mtime_ns: int):
    """Load saved Joblib forecasting bundle, refreshing when the file on disk changes."""
    return load_saved_forecaster(Path(model_path_str))


def main() -> None:
    init_db()
    inject_custom_css()

    # Load & clean dataset with caching
    csv_bytes = st.session_state.get("uploaded_csv_bytes")
    drop_dups = st.session_state.get("clean_drop_duplicates", False)
    rem_neg = st.session_state.get("clean_remove_neg_adr", True)
    cap_adr = float(st.session_state.get("clean_cap_adr", 1500.0))
    drop_zero = st.session_state.get("clean_drop_zero_guests", True)

    df_clean, val_report, load_err = _load_and_validate_cached(
        csv_bytes=csv_bytes,
        default_path_str=str(DATA_RAW_PATH),
        drop_duplicates=drop_dups,
        remove_neg_adr=rem_neg,
        cap_extreme_adr=cap_adr,
        drop_zero_guests=drop_zero,
    )

    if "forecast_bundle" not in st.session_state:
        model_mtime = MODEL_PATH.stat().st_mtime_ns if MODEL_PATH.exists() else 0
        saved_bundle = _load_persisted_model(str(MODEL_PATH), model_mtime)
        if saved_bundle is not None:
            st.session_state["forecast_bundle"] = saved_bundle

    # Sidebar branding & navigation
    with st.sidebar:
        st.markdown(f"## 🏨 {APP_NAME}")
        st.caption(APP_SUBTITLE)
        st.divider()

        selected_page = st.radio("Navigation", PAGES, label_visibility="visible")

        st.divider()
        hotel_options = ["All Hotels"]
        if df_clean is not None and "hotel" in df_clean.columns:
            hotel_options += sorted(df_clean["hotel"].dropna().unique().tolist())
        hotel_filter = st.selectbox("Property Scope", hotel_options)

        if df_clean is not None:
            st.caption(f"Loaded records: **{len(df_clean):,}**")
        if st.session_state.get("forecast_bundle") is not None:
            fb = st.session_state["forecast_bundle"]
            st.caption(f"Active Model: **{fb['chosen_model_name'].replace('Regressor', '')}**")

    if load_err:
        st.error(f"Dataset Load Error: {load_err}")

    # Filter dataframe by selected hotel property
    df_filtered = df_clean
    if df_clean is not None and hotel_filter != "All Hotels" and "hotel" in df_clean.columns:
        df_filtered = df_clean[df_clean["hotel"] == hotel_filter].copy()

    forecast_bundle = st.session_state.get("forecast_bundle")
    inventory_df = get_inventory_entries(hotel_filter)

    # Route to selected page
    if selected_page == "Executive Dashboard":
        executive_dashboard.render(df_filtered, inventory_df, forecast_bundle, hotel_filter)
    elif selected_page == "Data Management":
        data_management.render(df_clean, val_report)
    elif selected_page == "Exploratory Data Analysis":
        eda.render(df_filtered, hotel_filter)
    elif selected_page == "Demand Forecasting":
        updated_bundle = demand_forecasting.render(df_filtered, forecast_bundle, hotel_filter)
        if updated_bundle is not None:
            if updated_bundle is not forecast_bundle:
                _load_persisted_model.clear()
            st.session_state["forecast_bundle"] = updated_bundle
    elif selected_page == "Occupancy and Inventory Management":
        inventory_management.render(hotel_filter)
    elif selected_page == "Dynamic Pricing Engine":
        dynamic_pricing.render(df_filtered, forecast_bundle, inventory_df, hotel_filter)
    elif selected_page == "Explainable AI":
        explainable_ai.render(df_filtered, forecast_bundle, hotel_filter)
    elif selected_page == "Revenue Analytics":
        revenue_analytics.render(df_filtered, inventory_df, hotel_filter)
    elif selected_page == "Revenue Scenario Simulator":
        scenario_simulator.render()
    elif selected_page == "StayWise AI Copilot":
        copilot_page.render(df_filtered, forecast_bundle, inventory_df, hotel_filter)
    elif selected_page == "Reports":
        reports.render(df_filtered, forecast_bundle, hotel_filter)


if __name__ == "__main__":
    main()
