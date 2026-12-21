"""Page 10: StayWise AI Copilot."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd
import streamlit as st

from src.copilot import answer_copilot_question
from src.database import get_forecast_records, get_pricing_recommendations
from src.ui_theme import render_page_header


QUICK_PROMPTS = [
    "What is the average room price?",
    "Which months have higher booking demand?",
    "What is the cancellation rate?",
    "Why is the recommended price increasing?",
    "What are the important demand trends?",
    "What is our current occupancy and RevPAR?",
]


def render(
    df: Optional[pd.DataFrame],
    forecast_bundle: Optional[Dict[str, Any]],
    inventory_df: pd.DataFrame,
    hotel_filter: str,
) -> None:
    render_page_header(
        "StayWise AI Copilot",
        "Deterministic, data-grounded assistant powered directly by your loaded dataset, trained model, and SQLite records (no external LLM).",
    )

    if "copilot_history" not in st.session_state:
        st.session_state["copilot_history"] = []

    st.caption("Quick Questions:")
    cols = st.columns(3)
    selected_quick: Optional[str] = None
    for idx, prompt in enumerate(QUICK_PROMPTS):
        with cols[idx % 3]:
            if st.button(prompt, key=f"qp_{idx}", use_container_width=True):
                selected_quick = prompt

    user_q = st.chat_input("Ask StayWise AI Copilot about ADR, demand, cancellations, pricing, or occupancy...")
    active_question = selected_quick or user_q

    if active_question:
        recs_df = get_pricing_recommendations(limit=20)
        saved_fc_df = get_forecast_records(limit=60)
        resp = answer_copilot_question(
            question=active_question,
            df=df,
            forecast_bundle=forecast_bundle,
            inventory_df=inventory_df,
            latest_pricing_df=recs_df,
            hotel_filter=hotel_filter,
            saved_forecast_df=saved_fc_df,
        )
        st.session_state["copilot_history"].append(
            {
                "question": active_question,
                "answer": resp.answer,
                "sources": resp.sources,
                "data_available": resp.data_available,
            }
        )

    if not st.session_state["copilot_history"]:
        st.info("Click any quick question above or type your own question below to query your live metrics.")

    for turn in st.session_state["copilot_history"]:
        with st.chat_message("user"):
            st.markdown(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            if turn["sources"]:
                st.caption("Sources checked: " + " | ".join(turn["sources"]))

    if st.session_state["copilot_history"]:
        if st.button("Clear Conversation"):
            st.session_state["copilot_history"] = []
            st.rerun()
