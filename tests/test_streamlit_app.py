"""End-to-end Streamlit AppTest across all pages of StayWise AI."""

from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

from app import PAGES

APP_PATH = Path(__file__).resolve().parent.parent / "app.py"


def test_all_pages_render_without_exceptions():
    assert "About Project" not in PAGES
    assert len(PAGES) == 11
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    assert not at.exception, f"Initial Executive Dashboard raised exception: {at.exception}"
    assert not at.error, f"Initial Executive Dashboard rendered error: {at.error}"

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Page '{page_name}' raised exception: {at.exception}"
        assert not at.error, f"Page '{page_name}' rendered error: {at.error}"


def test_copilot_interaction_on_real_dataset():
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("StayWise AI Copilot").run()
    assert not at.exception

    # Click the first quick-prompt button: "What is the average room price?"
    at.button[0].click().run()
    assert not at.exception
    markdown_text = "\n".join(m.value for m in at.markdown)
    assert "$101.94" in markdown_text


def test_second_compatible_dataset_renders_all_pages():
    dates = pd.date_range("2025-01-01", periods=90, freq="D")
    rows = []
    for i, d in enumerate(dates):
        for j in range(10 + (i % 4)):
            rows.append(
                {
                    "hotel": "Harbor Grand" if j % 2 == 0 else "Alpine Lodge",
                    "is_canceled": 1 if j % 5 == 0 else 0,
                    "lead_time": 10 + (i % 25),
                    "stays_in_weekend_nights": 1 if d.dayofweek >= 4 else 0,
                    "stays_in_week_nights": 2,
                    "adults": 2,
                    "adr": 135.0 + (i % 7) * 5.0,
                    "arrival_date": d.strftime("%Y-%m-%d"),
                }
            )
    csv_bytes = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["uploaded_csv_bytes"] = csv_bytes
    at.session_state["uploaded_csv_name"] = "second_compatible.csv"
    at.session_state["forecast_bundle"] = None
    at.run()
    assert not at.exception
    assert not at.error

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Second CSV crashed on '{page_name}': {at.exception}"
        assert not at.error, f"Second CSV errored on '{page_name}': {at.error}"


def test_invalid_csv_upload_shows_error_and_recovers():
    bad_csv = b"hotel,adr\nCity Hotel,120.0\n"
    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.session_state["uploaded_csv_bytes"] = bad_csv
    at.session_state["uploaded_csv_name"] = "invalid.csv"
    at.run()

    assert not at.exception
    assert len(at.error) >= 1
    assert "Incompatible CSV schema" in at.error[0].value

    at.sidebar.radio[0].set_value("Data Management").run()
    assert not at.exception
    # Click "Use Default Dataset (hotels.csv)" to recover cleanly
    at.button[0].click().run()
    assert not at.exception
    assert not at.error


def test_inventory_ui_rejects_duplicate_and_supports_overwrite(tmp_path, monkeypatch):
    import src.database as db_mod
    import pages_modules.inventory_management as inv_page

    test_db = tmp_path / "ui_dup.db"
    db_mod.init_db(test_db)

    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    monkeypatch.setattr("app.get_inventory_entries", lambda hf="All Hotels": db_mod.get_inventory_entries(hf, db_path=test_db))
    monkeypatch.setattr(inv_page, "get_inventory_entries", lambda hf="All Hotels": db_mod.get_inventory_entries(hf, db_path=test_db))
    monkeypatch.setattr(
        inv_page,
        "add_inventory_entry",
        lambda *args, **kwargs: db_mod.add_inventory_entry(*args, db_path=test_db, **kwargs),
    )

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Occupancy and Inventory Management").run()
    assert not at.exception and not at.error

    # First submission succeeds (120 rooms, 84 sold -> 70.00%)
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert len(db_mod.get_inventory_entries(db_path=test_db)) == 1

    # Second identical submission must be rejected (count remains 1)
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "Duplicate entry prevented" in at.error[0].value
    assert len(db_mod.get_inventory_entries(db_path=test_db)) == 1

    # Checking overwrite updates in place (count remains 1)
    overwrite_cb = [c for c in at.checkbox if "Overwrite existing record" in c.label][0]
    overwrite_cb.check()
    at.number_input[1].set_value(96)
    at.button[0].click().run()
    assert not at.exception and not at.error
    entries = db_mod.get_inventory_entries(db_path=test_db)
    assert len(entries) == 1
    assert int(entries.iloc[0]["rooms_sold"]) == 96


def test_inventory_ui_handles_raw_sqlite_integrity_error_gracefully(tmp_path, monkeypatch):
    import sqlite3
    import src.database as db_mod
    import pages_modules.inventory_management as inv_page

    test_db = tmp_path / "ui_integrity.db"
    db_mod.init_db(test_db)

    monkeypatch.setattr(db_mod, "DB_PATH", test_db)
    monkeypatch.setattr("app.get_inventory_entries", lambda hf="All Hotels": db_mod.get_inventory_entries(hf, db_path=test_db))
    monkeypatch.setattr(inv_page, "get_inventory_entries", lambda hf="All Hotels": db_mod.get_inventory_entries(hf, db_path=test_db))

    call_count = {"n": 0}

    def fake_add(*args, **kwargs):
        call_count["n"] += 1
        if call_count["n"] == 1:
            return db_mod.add_inventory_entry(*args, db_path=test_db, **kwargs)
        raise sqlite3.IntegrityError("Duplicate inventory entry for same date, hotel, and room category.")

    monkeypatch.setattr(inv_page, "add_inventory_entry", fake_add)

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Occupancy and Inventory Management").run()

    # 1. Unique entry saves successfully
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert len(db_mod.get_inventory_entries(db_path=test_db)) == 1

    # 2. Duplicate entry raising sqlite3.IntegrityError shows friendly error and keeps app usable
    at.button[0].click().run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "already exists for this date, hotel, and room category" in at.error[0].value
    # App remains usable: summary KPIs and navigation still work without crash
    assert len(db_mod.get_inventory_entries(db_path=test_db)) == 1
    at.sidebar.radio[0].set_value("Executive Dashboard").run()
    assert not at.exception and not at.error


def test_copilot_matches_dashboard_and_saved_forecaster():
    from src.config import MODEL_PATH
    from src.forecasting import load_saved_forecaster

    bundle = load_saved_forecaster(MODEL_PATH)
    assert bundle is not None

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()

    # Check Executive Dashboard displays the exact saved bundle metrics and active bookings (75,010)
    dash_md = "\n".join(m.value for m in at.markdown)
    assert "75,010" in dash_md
    expected_mae = str(bundle["chosen_test_metrics"]["MAE"])
    expected_f7_avg = f"{bundle['forecast_7d']['predicted_bookings'].mean():.1f}"
    assert expected_mae in dash_md
    assert expected_f7_avg in dash_md

    # Check Demand Forecasting page displays the exact same saved bundle metrics
    at.sidebar.radio[0].set_value("Demand Forecasting").run()
    fc_md = "\n".join(m.value for m in at.markdown)
    assert expected_mae in fc_md

    # Check Copilot reports identical booking count, model metrics, target label, and 7-day forecast
    at.sidebar.radio[0].set_value("StayWise AI Copilot").run()
    cancel_btn = [b for b in at.button if "cancellation rate" in b.label][0]
    cancel_btn.click().run()
    trends_btn = [b for b in at.button if "demand trends" in b.label][0]
    trends_btn.click().run()
    assert not at.exception and not at.error
    copilot_md = "\n".join(m.value for m in at.markdown)
    assert "75,010" in copilot_md
    assert expected_mae in copilot_md
    assert expected_f7_avg in copilot_md
    expected_target = "Non-canceled arrivals only" if bundle.get("exclude_canceled") else "Total arrivals"
    assert expected_target in copilot_md


def test_reports_forecast_exports_include_metadata_and_separate_labels():
    from pages_modules.reports import build_active_forecast_export_df, prepare_saved_forecasts_export_df
    from src.config import MODEL_PATH
    from src.forecasting import load_saved_forecaster

    bundle = load_saved_forecaster(MODEL_PATH)
    assert bundle is not None

    export_df = build_active_forecast_export_df(bundle, horizon_days=30)
    expected_cols = [
        "model_name",
        "hotel_scope",
        "forecast_target",
        "horizon_days",
        "generated_at",
        "target_date",
        "predicted_bookings",
        "lower_estimate",
        "upper_estimate",
    ]
    assert list(export_df.columns) == expected_cols
    assert len(export_df) == 30
    assert int(export_df["horizon_days"].iloc[0]) == 30
    assert export_df["model_name"].iloc[0] == bundle["chosen_model_name"]
    assert export_df["hotel_scope"].iloc[0] == bundle["hotel_filter"]
    expected_target = "Non-canceled arrivals only" if bundle.get("exclude_canceled") else "Total arrivals"
    assert export_df["forecast_target"].iloc[0] == expected_target
    assert "UTC" in str(export_df["generated_at"].iloc[0])
    assert export_df["target_date"].is_monotonic_increasing
    assert export_df["predicted_bookings"].mean() == bundle["forecast_30d"]["predicted_bookings"].mean()

    # Saved forecasts export preserves newest run first and target_date ascending within each run
    sample_saved = pd.DataFrame(
        [
            {"id": 4, "run_id": "20261221135505", "target_date": "2017-09-30", "created_at": "2026-12-21 13:55:05 UTC"},
            {"id": 3, "run_id": "20261221135505", "target_date": "2017-09-01", "created_at": "2026-12-21 13:55:05 UTC"},
            {"id": 2, "run_id": "20261221135035", "target_date": "2017-09-07", "created_at": "2026-12-21 13:50:35 UTC"},
            {"id": 1, "run_id": "20261221135035", "target_date": "2017-09-01", "created_at": "2026-12-21 13:50:35 UTC"},
        ]
    )
    sorted_saved = prepare_saved_forecasts_export_df(sample_saved)
    assert list(sorted_saved["id"]) == [3, 4, 1, 2]

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    at.run()
    at.sidebar.radio[0].set_value("Reports").run()
    assert not at.exception and not at.error
    subheaders = [s.value for s in at.subheader]
    assert any("Saved Forecast Runs" in s for s in subheaders)
    assert any("Active Model 30-Day Forecast" in s for s in subheaders)

    # Verify rendered dataframes feeding the download buttons have all 9 metadata columns & ascending target_date
    active_tables = [d.value for d in at.dataframe if list(d.value.columns) == expected_cols]
    assert len(active_tables) == 1
    assert len(active_tables[0]) == 30
    assert active_tables[0]["target_date"].is_monotonic_increasing

    saved_tables = [d.value for d in at.dataframe if "run_id" in d.value.columns]
    if saved_tables:
        for _, grp in saved_tables[0].groupby("run_id", sort=False):
            assert grp["target_date"].is_monotonic_increasing

    dl_btns = at.get("download_button")
    assert len(dl_btns) >= 3


def test_app_starts_cleanly_without_model_or_existing_db(tmp_path, monkeypatch):
    import src.database as db_mod

    fresh_db = tmp_path / "subdir" / "fresh_staywise.db"
    assert not fresh_db.exists()

    orig_init_db = db_mod.init_db
    orig_get_inv = db_mod.get_inventory_entries
    orig_get_fc = db_mod.get_forecast_records
    orig_get_pr = db_mod.get_pricing_recommendations
    orig_get_settings = db_mod.get_user_settings

    monkeypatch.setattr(db_mod, "init_db", lambda db_path=fresh_db: orig_init_db(fresh_db))
    monkeypatch.setattr(db_mod, "get_inventory_entries", lambda hotel_name=None, db_path=fresh_db: orig_get_inv(hotel_name, db_path=fresh_db))
    monkeypatch.setattr(db_mod, "get_forecast_records", lambda limit=300, db_path=fresh_db: orig_get_fc(limit=limit, db_path=fresh_db))
    monkeypatch.setattr(db_mod, "get_pricing_recommendations", lambda limit=200, db_path=fresh_db: orig_get_pr(limit=limit, db_path=fresh_db))
    monkeypatch.setattr(db_mod, "get_user_settings", lambda db_path=fresh_db: orig_get_settings(db_path=fresh_db))

    at = AppTest.from_file(APP_PATH, default_timeout=60)
    # Simulate missing/unavailable model bundle on startup
    at.session_state["forecast_bundle"] = None
    at.run()

    assert fresh_db.exists()
    assert not at.exception and not at.error
    assert len(orig_get_settings(db_path=fresh_db)) == 6

    for page_name in PAGES:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Missing-model/fresh-DB crashed on '{page_name}': {at.exception}"
        assert not at.error, f"Missing-model/fresh-DB errored on '{page_name}': {at.error}"
