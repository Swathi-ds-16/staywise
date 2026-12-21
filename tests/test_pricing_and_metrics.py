"""Tests for dynamic pricing, revenue metrics, inventory, SQLite, and copilot."""

import pandas as pd
import pytest

from src.copilot import answer_copilot_question
from src.database import (
    add_inventory_entry,
    get_inventory_entries,
    get_pricing_recommendations,
    init_db,
    save_pricing_recommendation,
)
from src.metrics import (
    aggregate_inventory_chart_data,
    calculate_revenue_metrics,
    compute_inventory_kpis,
    simulate_revenue_scenario,
)
from src.pricing import classify_demand_level, compute_dynamic_price


def test_pricing_strategies_and_guardrails():
    cons = compute_dynamic_price(
        base_rate=100.0,
        forecasted_demand=130.0,
        historical_avg_demand=100.0,
        strategy="Conservative",
        min_price=60.0,
        max_price=200.0,
    )
    resp = compute_dynamic_price(
        base_rate=100.0,
        forecasted_demand=130.0,
        historical_avg_demand=100.0,
        strategy="Demand Responsive",
        min_price=60.0,
        max_price=200.0,
    )
    assert cons.demand_level == "Very High"
    assert resp.recommended_price > cons.recommended_price > 100.0

    # Price ceiling enforcement
    capped = compute_dynamic_price(
        base_rate=180.0,
        forecasted_demand=200.0,
        historical_avg_demand=100.0,
        strategy="Demand Responsive",
        min_price=50.0,
        max_price=190.0,
        actual_occupancy_pct=92.0,
        max_adjustment_pct=40.0,
    )
    assert capped.recommended_price == 190.0


def test_pricing_occupancy_only_applied_when_supplied():
    no_occ = compute_dynamic_price(100.0, 105.0, 100.0, "Balanced", 50.0, 200.0, actual_occupancy_pct=None)
    high_occ = compute_dynamic_price(100.0, 105.0, 100.0, "Balanced", 50.0, 200.0, actual_occupancy_pct=90.0)
    assert no_occ.occupancy_pct is None
    assert high_occ.occupancy_pct == 90.0
    assert high_occ.recommended_price > no_occ.recommended_price


def test_pricing_invalid_inputs():
    assert classify_demand_level(0.70) == "Very Low"
    with pytest.raises(ValueError):
        compute_dynamic_price(-10.0, 100.0, 100.0)
    with pytest.raises(ValueError):
        compute_dynamic_price(100.0, 100.0, 100.0, min_price=200.0, max_price=100.0)
    with pytest.raises(ValueError):
        compute_dynamic_price(100.0, 100.0, 100.0, actual_occupancy_pct=115.0)
    with pytest.raises(ValueError):
        compute_dynamic_price(100.0, 100.0, 100.0, strategy="UnknownStrategy")


def test_revenue_metrics_and_invalid_inputs():
    res = calculate_revenue_metrics(room_revenue=10000.0, rooms_sold=80, available_room_nights=100)
    assert res["adr"] == pytest.approx(125.0)
    assert res["revpar"] == pytest.approx(100.0)
    assert res["occupancy_pct"] == pytest.approx(80.0)

    # Zero rooms sold -> ADR 0, RevPAR 0
    zero_res = calculate_revenue_metrics(0.0, 0, 100)
    assert zero_res["adr"] == 0.0
    assert zero_res["occupancy_pct"] == 0.0

    with pytest.raises(ValueError):
        calculate_revenue_metrics(1000.0, 110, 100)  # rooms_sold > available
    with pytest.raises(ValueError):
        calculate_revenue_metrics(1000.0, 10, 0)  # zero available rooms
    with pytest.raises(ValueError):
        calculate_revenue_metrics(-50.0, 10, 100)  # negative revenue


def test_scenario_simulator():
    sim = simulate_revenue_scenario(
        room_price=120.0,
        expected_occupancy_pct=75.0,
        available_rooms=100,
        num_days=10,
        baseline_room_price=100.0,
        baseline_occupancy_pct=75.0,
    )
    assert sim["available_room_nights"] == 1000
    assert sim["simulated_rooms_sold"] == 750.0
    assert sim["simulated_revenue"] == 90000.0
    assert sim["simulated_revpar"] == 90.0
    assert sim["simulated_revenue_delta"] == 15000.0
    assert sim["is_simulation"] is True


def test_sqlite_inventory_and_pricing_persistence(tmp_path):
    db_file = tmp_path / "test_staywise.db"
    init_db(db_file)

    add_inventory_entry(
        entry_date="2026-12-21",
        hotel_name="City Hotel",
        room_category="Standard Room (A)",
        total_rooms=100,
        rooms_sold=80,
        room_revenue=9600.0,
        db_path=db_file,
    )
    inv_df = get_inventory_entries("City Hotel", db_path=db_file)
    assert len(inv_df) == 1
    kpis = compute_inventory_kpis(inv_df)
    assert kpis["has_valid_inventory"] is True
    assert kpis["occupancy_pct"] == 80.0
    assert kpis["adr"] == 120.0
    assert kpis["revpar"] == 96.0

    # Invalid inventory rejected
    with pytest.raises(ValueError):
        add_inventory_entry("2026-12-21", "City Hotel", "Standard", 50, 60, db_path=db_file)

    save_pricing_recommendation(
        target_date="2026-12-22",
        hotel_name="City Hotel",
        room_category="Standard Room (A)",
        base_price=110.0,
        recommended_price=121.0,
        pct_adjustment=10.0,
        strategy="Balanced",
        demand_level="High",
        forecasted_demand=120.0,
        occupancy_pct=80.0,
        reason="High forecasted demand.",
        db_path=db_file,
    )
    recs = get_pricing_recommendations(db_path=db_file)
    assert len(recs) == 1
    assert recs.iloc[0]["recommended_price"] == 121.0


def test_copilot_grounding_and_missing_inventory():
    df = pd.DataFrame(
        {
            "hotel": ["City Hotel", "City Hotel"],
            "arrival_date": pd.to_datetime(["2017-07-01", "2017-08-01"]),
            "arrival_month_num": [7, 8],
            "arrival_month_name": ["July", "August"],
            "is_weekend_arrival": [True, False],
            "is_canceled": [0, 1],
            "adr": [100.0, 150.0],
            "lead_time": [10, 20],
            "total_nights": [2, 3],
            "estimated_booking_value": [200.0, 0.0],
        }
    )
    adr_resp = answer_copilot_question("What is the average room price?", df)
    assert "$125.00" in adr_resp.answer
    assert adr_resp.data_available is True

    occ_resp = answer_copilot_question("What is our current occupancy?", df, inventory_df=pd.DataFrame())
    assert occ_resp.data_available is False
    assert "cannot be computed" in occ_resp.answer.lower()


def test_pricing_low_medium_high_demand_and_inventory_schema_guard():
    for strat in ("Conservative", "Balanced", "Demand Responsive"):
        low_rec = compute_dynamic_price(100.0, 65.0, 100.0, strategy=strat)
        med_rec = compute_dynamic_price(100.0, 100.0, 100.0, strategy=strat)
        high_rec = compute_dynamic_price(100.0, 135.0, 100.0, strategy=strat)
        assert low_rec.recommended_price < med_rec.recommended_price == 100.0 < high_rec.recommended_price

    # Malformed inventory dataframe without required columns returns unavailable safely
    malformed = pd.DataFrame({"hotel_name": ["City Hotel"]})
    kpis = compute_inventory_kpis(malformed)
    assert kpis["has_valid_inventory"] is False


def test_sqlite_connection_closes_cleanly_on_windows():
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as td:
        db_file = Path(td) / "clean_close.db"
        init_db(db_file)
        add_inventory_entry("2026-12-21", "City Hotel", "Standard", 50, 40, 4800.0, db_path=db_file)
        assert len(get_inventory_entries(db_path=db_file)) == 1


def test_duplicate_inventory_prevention_and_weighted_chart_aggregation(tmp_path):
    db_file = tmp_path / "dup_inv.db"
    init_db(db_file)

    first_id = add_inventory_entry(
        "2026-12-21", "City Hotel", "Standard Room (A)", 120, 84, 9240.0, db_path=db_file
    )
    single_df = get_inventory_entries(db_path=db_file)
    chart_single = aggregate_inventory_chart_data(single_df)
    assert len(chart_single) == 1
    assert chart_single.iloc[0]["occupancy_pct"] == 70.0

    # Duplicate submission for same date/hotel/category is blocked by default
    with pytest.raises(ValueError, match="Duplicate entry prevented"):
        add_inventory_entry(
            "2026-12-21", "City Hotel", "Standard Room (A)", 120, 84, 9240.0, db_path=db_file
        )
    assert len(get_inventory_entries(db_path=db_file)) == 1

    # Explicit replace_existing updates in place without creating a second row
    updated_id = add_inventory_entry(
        "2026-12-21", "City Hotel", "Standard Room (A)", 120, 96, 10560.0, db_path=db_file, replace_existing=True
    )
    assert updated_id == first_id
    updated_df = get_inventory_entries(db_path=db_file)
    assert len(updated_df) == 1
    assert int(updated_df.iloc[0]["rooms_sold"]) == 96

    # Even if two rows exist for the same date & category (e.g., two properties), chart uses weighted occupancy (70%, never 140%)
    dup_df = pd.DataFrame(
        [
            {"entry_date": "2026-12-21", "room_category": "Standard Room (A)", "total_rooms": 120, "rooms_sold": 84},
            {"entry_date": "2026-12-21", "room_category": "Standard Room (A)", "total_rooms": 120, "rooms_sold": 84},
        ]
    )
    chart_dup = aggregate_inventory_chart_data(dup_df)
    assert len(chart_dup) == 1
    assert chart_dup.iloc[0]["occupancy_pct"] == 70.0


def test_copilot_labels_historical_vs_saved_forecasts_and_scope():
    df = pd.DataFrame(
        {
            "hotel": ["City Hotel", "City Hotel", "Resort Hotel"],
            "arrival_date": pd.to_datetime(["2017-07-01", "2017-07-02", "2017-07-03"]),
            "arrival_month_num": [7, 7, 7],
            "arrival_month_name": ["July", "July", "July"],
            "is_weekend_arrival": [True, True, False],
            "is_canceled": [0, 1, 0],
            "adr": [100.0, 120.0, 140.0],
            "lead_time": [10, 20, 30],
            "total_nights": [2, 2, 3],
            "estimated_booking_value": [200.0, 0.0, 420.0],
        }
    )
    bundle = {
        "chosen_model_name": "RandomForestRegressor",
        "hotel_filter": "All Hotels",
        "exclude_canceled": True,
        "chosen_test_metrics": {"MAE": 17.25, "RMSE": 21.98, "WAPE (%)": 16.18, "sMAPE (%)": 15.86},
        "forecast_7d": pd.DataFrame({"predicted_bookings": [96.0, 106.1, 119.3]}),
        "permutation_importance_df": pd.DataFrame({"feature": ["lag_7", "rolling_mean_7", "day_of_week"]}),
    }
    saved_fc = pd.DataFrame(
        [
            {
                "run_id": "20261221135035",
                "model_name": "HistGradientBoostingRegressor",
                "hotel_filter": "All Hotels",
                "horizon_days": 7,
                "predicted_bookings": 164.9,
                "created_at": "2026-12-21 13:50:35 UTC",
            }
        ]
    )

    resp = answer_copilot_question(
        "What are the important demand trends?",
        df=df,
        forecast_bundle=bundle,
        hotel_filter="City Hotel",
        saved_forecast_df=saved_fc,
    )
    assert "Historical Dataset Observed Metrics" in resp.answer
    assert "Active / Saved Forecast Model" in resp.answer
    assert "Non-canceled arrivals only" in resp.answer
    assert "Scope Notice" in resp.answer
    assert "Latest Saved Forecast Run in SQLite" in resp.answer
    assert "17.25" in resp.answer
    assert "164.9" in resp.answer
