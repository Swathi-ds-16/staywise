# StayWise AI — Hotel Revenue & Demand Optimization Platform

StayWise AI is a lightweight, CPU-only hospitality analytics, demand forecasting, and dynamic pricing application built with Python, Streamlit, Pandas, Scikit-learn, Plotly, and SQLite. It turns raw hotel reservation CSVs and operator-logged room inventory into validated KPIs, chronological demand forecasts, explainable rate recommendations, and audit-ready CSV exports—without GPUs, deep learning frameworks, or external LLM APIs.

---

## Live Demo & Screenshots

- **Live Demo (Render):** [https://staywise-lwkb.onrender.com](https://staywise-lwkb.onrender.com) *(Free tier may take ~30–60s to wake up on first load after inactivity)*
- **Screenshots:**
  - *Placeholder — Executive Dashboard (`executive_dashboard.png`)*
  - *Placeholder — Demand Forecasting & Test Evaluation (`demand_forecasting.png`)*
  - *Placeholder — Dynamic Pricing & Rule Audit Trail (`dynamic_pricing.png`)*

---

## Business Problem

Hotel revenue managers frequently deal with three disconnected problems:
1. **Unvalidated booking exports:** Raw reservation CSVs contain missing values, invalid calendar dates, negative rates, zero-guest anomalies, and duplicate group bookings that distort KPIs.
2. **Misleading occupancy & revenue assumptions:** Reservation logs alone do not contain property room capacity or confirmed rooms sold—inferring Occupancy or RevPAR from booking counts alone produces false metrics.
3. **Opaque pricing & forecasts:** Black-box predictions without baseline benchmarks or rule audit trails cannot be defended in commercial pricing reviews.

StayWise AI enforces strict separation between **historical reservation estimates**, **verified room-inventory KPIs**, and **what-if scenario simulations**, while benchmarking ML forecasts against a Naive Lag-7 baseline using standard regression error metrics (`MAE`, `RMSE`, `WAPE`, `sMAPE`).

---

## Key Features (11 Application Pages)

1. **Executive Dashboard** — Portfolio KPIs (total & active bookings, cancellation rate, mean/median ADR, estimated booking value, and verified Occupancy/RevPAR when inventory is logged) with interactive Plotly trends and property scope filtering (`All Hotels`, `City Hotel`, `Resort Hotel`).
2. **Data Management** — Automated schema checks, arrival date parsing, anomaly auditing (missing values, exact duplicates, negative/extreme ADRs, zero-guest rows), configurable cleaning toggles, and custom compatible CSV upload/reset.
3. **Exploratory Data Analysis** — Monthly seasonality, weekday/weekend arrival patterns, ADR distributions, room-type pricing, cancellation drivers by deposit type & lead time, and guest origin mix.
4. **Demand Forecasting** — Leakage-free lag/rolling/cyclical feature engineering and chronological Train / Validation / Test evaluation comparing a Naive Lag-7 baseline against `HistGradientBoostingRegressor` and `RandomForestRegressor` (`n_jobs=1`), plus recursive 7-day and 30-day forward estimates and Joblib persistence.
5. **Occupancy and Inventory Management** — SQLite-backed daily inventory logging (`total_rooms`, `rooms_sold`, optional `room_revenue`) with duplicate-entry protection, overwrite option, and room-weighted occupancy aggregation.
6. **Dynamic Pricing Engine** — Rule-based rate recommendations (`Conservative`, `Balanced`, `Demand Responsive`) with configurable price floors/ceilings, adjustment caps, optional verified-occupancy modifier, and step-by-step audit rationale.
7. **Explainable AI** — Held-out test-set Permutation Importance, RandomForest split importance, saved pricing rationale inspection, and demand trend drivers.
8. **Revenue Analytics** — Strict separation between verified inventory KPIs (`Occupancy`, `ADR`, `RevPAR`) and CSV reservation value estimates, plus a deterministic KPI calculator.
9. **Revenue Scenario Simulator** — Interactive what-if revenue and RevPAR sensitivity modeling explicitly labeled as user-assumption projections.
10. **StayWise AI Copilot** — Deterministic, data-grounded assistant answering revenue, demand, cancellation, forecast, and pricing questions directly from the active dataset, model bundle, and SQLite tables.
11. **Reports** — Audit-ready CSV exports (`model_name`, `hotel_scope`, `forecast_target`, `horizon_days`, `generated_at`) for saved forecasts, active 30-day forecasts, pricing recommendations, and revenue summaries.

---

## Architecture & Data Flow

```text
  [data/raw/hotels.csv or Uploaded CSV]
                   │
                   ▼
   src/data_validation.py (Schema check, date parsing, anomaly audit, cleaning)
                   │
        ┌──────────┴──────────┐
        ▼                     ▼
  src/metrics.py       src/forecasting.py
  (Historical KPIs)    (Chronological Train/Val/Test + Recursive 7d/30d)
        │                     │
        │                     ▼
        │              models/demand_forecaster.joblib
        │                     │
        ▼                     ▼
  [User Room Inventory] ──► src/database.py (SQLite: data/staywise.db)
        │                     │
        └──────────┬──────────┘
                   ▼
    src/pricing.py + src/copilot.py + pages_modules/*
    (Rule-Based Dynamic Pricing, Grounded Copilot, Plotly Dashboards, CSV Exports)
```

---

## Tech Stack

| Layer | Technology |
| :--- | :--- |
| **UI & App Framework** | Streamlit (`1.69.0`), custom CSS enterprise theme |
| **Data Processing** | Pandas (`3.1.2`), NumPy (`2.4.6`) |
| **Machine Learning** | Scikit-learn (`1.9.1`), Joblib (`1.6.0`) |
| **Visualization** | Plotly (`7.2.0`) |
| **Persistence** | SQLite (`sqlite3` standard library, auto-initialized) |
| **Testing** | Pytest (`9.2.0`) with `streamlit.testing.v1.AppTest` |
| **Hosting** | Render Python Web Service (`render.yaml`) |

---

## Project Structure

```text
staywise/
├── .streamlit/
│   └── config.toml                 # Theme & headless server settings
├── data/
│   └── raw/
│       └── hotels.csv              # Primary Hotel Booking Demand dataset
├── models/
│   └── demand_forecaster.joblib    # Pre-trained Joblib demand forecasting bundle
├── pages_modules/                  # 11 modular Streamlit page renderers
├── src/                            # Validation, DB, forecasting, pricing, metrics, Copilot, theme
├── tests/                          # 31 unit & AppTest integration tests
├── app.py                          # Streamlit application entry point
├── LICENSE                         # MIT License
├── pyproject.toml                  # Pytest configuration
├── README.md
├── render.yaml                     # Render Blueprint configuration
└── requirements.txt                # Pinned CPU-compatible Python dependencies
```

---

## Local Setup & Run Instructions

```powershell
# 1. Clone the repository
git clone https://github.com/Swathi-ds-16/staywise.git
cd staywise

# 2. Create and activate a Python 3.11 virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install pinned dependencies
pip install -r requirements.txt

# 4. Run the automated test suite (31 unit & integration tests)
pytest -v

# 5. Launch the application
streamlit run app.py
```

*(On Linux/macOS, activate the environment with `source .venv/bin/activate`.)*

---

## Deploy on Render (Free Python Web Service)

This repository includes a verified [`render.yaml`](render.yaml) Blueprint and [`.streamlit/config.toml`](.streamlit/config.toml).

### Option A: Blueprint Deploy (`render.yaml`)
1. Push your branch to `https://github.com/Swathi-ds-16/staywise`.
2. In the **Render Dashboard**, click **New +** → **Blueprint**, connect `Swathi-ds-16/staywise` (`main` branch), and click **Apply**.

### Option B: Manual Python Web Service Settings
- **Runtime:** `Python 3`
- **Plan:** `Free`
- **Branch:** `main`
- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `streamlit run app.py --server.address 0.0.0.0 --server.port ${PORT:-10000} --server.headless true`
- **Health Check Path:** `/_stcore/health`
- **Environment Variable:** `PYTHON_VERSION` = `3.11.9`

*Cloud Operations Note: `data/staywise.db` is excluded from Git and auto-initializes on startup. Because Render's free tier uses an ephemeral filesystem, runtime SQLite entries reset on redeploy/restart; use the **Reports** page to export CSV snapshots.*

---

## Verified Baseline Results (`data/raw/hotels.csv`)

- **Dataset Size:** `119,390` raw records → `119,209` validated records (`1` negative ADR and `180` zero-guest rows removed; `31,994` exact duplicates flagged and retained by default; `0` invalid dates).
- **Chronological Split (`765` feature-ready days):**
  - Train: `2015-07-29` to `2017-01-13` (`535` days)
  - Validation: `2017-01-14` to `2017-05-08` (`115` days)
  - Test: `2017-05-09` to `2017-08-31` (`115` days)
- **Held-Out Test Metrics (All Hotels, Total Arrivals — `exclude_canceled=False`):**
  - **Naive Baseline (Lag-7):** MAE `44.87` | RMSE `57.69` | WAPE `25.19%` | sMAPE `24.05%`
  - **HistGradientBoostingRegressor:** MAE `31.83` | RMSE `41.33` | WAPE `17.87%` | sMAPE `17.39%`
  - **RandomForestRegressor (Selected):** MAE `31.62` | RMSE `42.12` | WAPE `17.75%` | sMAPE `17.38%`
- **Non-Canceled Arrivals Mode (`exclude_canceled=True`, `75,010` active bookings):**
  - **RandomForestRegressor:** Test MAE `17.25` | RMSE `21.98` | WAPE `16.18%` | sMAPE `15.86%`

*Scope Note: The dataset contains completed historical booking records, not live booking-curve pickup snapshots. Forecasts represent historical-pattern arrival estimates, not live pickup predictions.*

---

## Dataset Attribution

Primary dataset: **Hotel Booking Demand Dataset**, published by:

> Nuno Antonio, Ana de Almeida, and Luis Nunes (2019). *"Hotel booking demand datasets"*,
> *Data in Brief*, Volume 22, February 2019, Pages 41–49, Elsevier.
> DOI: `10.1016/j.dib.2018.11.126`

---

## Author & Contact

**Swathi Karunakaran**
- **GitHub:** [https://github.com/Swathi-ds-16](https://github.com/Swathi-ds-16)
- **Repository:** [https://github.com/Swathi-ds-16/staywise](https://github.com/Swathi-ds-16/staywise)
- **LinkedIn:** [https://www.linkedin.com/in/swathi-k100216](https://www.linkedin.com/in/swathi-k100216)
