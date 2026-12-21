"""Enterprise UI theme, custom CSS, KPI cards, and Plotly chart styling."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE


def inject_custom_css() -> None:
    """Apply clean enterprise hotel-tech styling to Streamlit."""
    st.markdown(
        f"""
        <style>
        /* App background & typography */
        .stApp {{
            background-color: {PALETTE["bg"]};
            color: {PALETTE["navy"]};
            font-family: "Inter", "Segoe UI", -apple-system, BlinkMacSystemFont, sans-serif;
        }}
        /* Sidebar styling */
        section[data-testid="stSidebar"] {{
            background-color: {PALETTE["navy"]};
            color: #F8FAFC;
        }}
        section[data-testid="stSidebar"] * {{
            color: #E2E8F0 !important;
        }}
        section[data-testid="stSidebar"] .stSelectbox label,
        section[data-testid="stSidebar"] .stRadio label {{
            color: #94A3B8 !important;
            font-size: 0.82rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }}
        section[data-testid="stSidebar"] div[data-baseweb="select"] > div {{
            background-color: {PALETTE["slate"]} !important;
            border-color: #334155 !important;
        }}
        /* Page Header Banner */
        .sw-header {{
            background: linear-gradient(135deg, {PALETTE["navy"]} 0%, {PALETTE["slate"]} 100%);
            padding: 1.25rem 1.6rem;
            border-radius: 12px;
            color: #FFFFFF;
            margin-bottom: 1.2rem;
            border-left: 5px solid {PALETTE["amber"]};
            box-shadow: 0 4px 14px rgba(15, 23, 42, 0.08);
        }}
        .sw-header h1 {{
            margin: 0;
            font-size: 1.55rem;
            font-weight: 700;
            color: #FFFFFF;
        }}
        .sw-header p {{
            margin: 0.3rem 0 0 0;
            font-size: 0.92rem;
            color: #CBD5E1;
        }}
        /* KPI Card */
        .sw-kpi-card {{
            background: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1rem 1.15rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            height: 100%;
        }}
        .sw-kpi-label {{
            font-size: 0.78rem;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: {PALETTE["muted"]};
            margin-bottom: 0.3rem;
        }}
        .sw-kpi-value {{
            font-size: 1.65rem;
            font-weight: 700;
            color: {PALETTE["navy"]};
            line-height: 1.2;
        }}
        .sw-kpi-sub {{
            font-size: 0.80rem;
            color: {PALETTE["muted"]};
            margin-top: 0.35rem;
        }}
        .sw-badge {{
            display: inline-block;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .sw-badge-teal {{ background: {PALETTE["teal_light"]}; color: #0F766E; }}
        .sw-badge-amber {{ background: {PALETTE["amber_light"]}; color: #B45309; }}
        .sw-badge-red {{ background: {PALETTE["crimson_light"]}; color: #B91C1C; }}
        .sw-badge-green {{ background: {PALETTE["emerald_light"]}; color: #047857; }}
        .sw-card {{
            background: {PALETTE["card"]};
            border: 1px solid {PALETTE["border"]};
            border-radius: 10px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 1rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a consistent enterprise banner at the top of each page."""
    st.markdown(
        f"""
        <div class="sw-header">
            <h1>{title}</h1>
            <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtext: str = "",
    accent_color: str = PALETTE["teal"],
) -> None:
    """Render a styled KPI card."""
    st.markdown(
        f"""
        <div class="sw-kpi-card" style="border-top: 3px solid {accent_color};">
            <div class="sw-kpi-label">{label}</div>
            <div class="sw-kpi-value">{value}</div>
            <div class="sw-kpi-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent typography, margins, and transparent clean grid to Plotly figures."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=24, t=48, b=28),
        font=dict(family="Inter, Segoe UI, sans-serif", color=PALETTE["navy"], size=12),
        title_font=dict(size=15, color=PALETTE["navy"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=False, linecolor=PALETTE["border"])
    fig.update_yaxes(gridcolor="#F1F5F9", linecolor=PALETTE["border"])
    return fig
