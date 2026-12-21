# StayWise AI – Intelligent Hotel Revenue Optimization Platform

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://share.streamlit.io/deploy?repository=swathikarunakaran11-bit/staywise-ai&branch=main&mainModule=app.py)

StayWise AI is a lightweight, CPU-only hotel revenue optimization platform built with Python, Streamlit, Pandas, Scikit-learn, Plotly, SQLite, and Joblib. It is specifically engineered to run smoothly on standard laptops (e.g., Windows 10, Intel i7-6600U, 12 GB RAM, integrated graphics) without deep learning, GPUs, Docker, or external LLM APIs.

---

## Live Demo & Deployment

- **GitHub Repository:** [swathikarunakaran11-bit/staywise-ai](https://github.com/swathikarunakaran11-bit/staywise-ai)
- **Streamlit Community Cloud (One-Click Deploy):** [Deploy `app.py` on Streamlit Cloud](https://share.streamlit.io/deploy?repository=swathikarunakaran11-bit/staywise-ai&branch=main&mainModule=app.py)
- **Target Live Demo URL:** `https://staywise-ai.streamlit.app` *(set App URL to `staywise-ai` under Streamlit Cloud **App Settings** after deploying `main` → `app.py`; note that local SQLite edits in `data/staywise.db` reset when a Community Cloud container restarts or sleeps).*

---

## Key Features (11 Application Pages)

1. **Executive Dashboard** — Portfolio KPIs (total bookings, cancellation rate, mean/median ADR, estimated booking value, and verified occupancy/RevPAR when room inventory is supplied) with interactive Plotly charts.
2. **Data Management** — Load `data/raw/hotels.csv` or upload a compatible CSV, inspect missing values, exact duplicates, invalid dates, negative/outlier ADRs, zero-guest rows, and configure cleaning rules.
3. **Exploratory Data Analysis** — Monthly seasonality, weekday/weekend arrival patterns, ADR distributions, room-type pricing, cancellation rates by deposit type & lead time, and guest origin breakdown.
4. **Demand Forecasting** — Chronological Train / Validation / Test pipeline comparing a Naive Lag-7 Baseline against CPU-optimized `HistGradientBoostingRegressor` and `RandomForestRegressor` (`n_jobs=1`), evaluated with MAE, RMSE, WAPE, and sMAPE, plus recursive 7-day and 30-day historical-pattern estimates and Joblib persistence.
5. **Occupancy and Inventory Management** — SQLite-backed entry and validation of real hotel room capacity (`total_rooms`), `rooms_sold`, and optional `room_revenue` to compute verified Occupancy, ADR, and RevPAR.
6. **Dynamic Pricing Engine** — Transparent, rule-based pricing recommendations (`Conservative`, `Balanced`, `Demand Responsive`) with configurable price floors/ceilings, adjustment caps, optional inventory occupancy modifier, and step-by-step audit rationale.
7. **Explainable AI** — Test-set Permutation Importance, RandomForest split importance, pricing decision audit trails, and historical demand trend drivers.
8. **Revenue Analytics** — Strict separation of verified inventory metrics (`ADR = room revenue / rooms sold`, `RevPAR = room revenue / available room nights`, `Occupancy = rooms sold / available room nights × 100`) from historical CSV reservation estimates.
9. **Revenue Scenario Simulator** — What-if revenue and RevPAR sensitivity modeling using explicitly labeled user assumptions (never presented as actual business performance).
10. **StayWise AI Copilot** — Deterministic, data-grounded assistant answering questions from the loaded dataset, trained model, and SQLite records without external LLM APIs.
11. **Reports** — Audit-ready CSV exports (`model_name`, `hotel_scope`, `forecast_target`, `horizon_days`, `generated_at`, ascending `target_date`) for saved forecasts, active 30-day forecasts, pricing recommendations, and revenue summaries.

---

## Project Structure

```text
staywise-ai/
├── app.py                          # Main Streamlit application & sidebar navigation
├── pyproject.toml                  # Pytest configuration
├── requirements.txt                # Minimal CPU-only Python dependencies
├── README.md
├── data/
│   ├── raw/
│   │   └── hotels.csv              # Primary Hotel Booking Demand dataset
│   ├── processed/
│   └── staywise.db                 # SQLite database (auto-initialized on startup)
├── models/
│   └── demand_forecaster.joblib    # Saved Joblib demand forecasting bundle
├── src/
│   ├── config.py                   # Paths, palette, strategies, schema constants
│   ├── copilot.py                  # Deterministic data-grounded Copilot engine
│   ├── data_validation.py          # Schema checks, date parsing, anomaly auditing
│   ├── database.py                 # SQLite schema & CRUD helpers
│   ├── forecasting.py              # Chronological ML demand forecasting pipeline
│   ├── metrics.py                  # Historical KPIs, Occupancy/ADR/RevPAR, Simulator
│   ├── pricing.py                  # Rule-based Dynamic Pricing Engine
│   └── ui_theme.py                 # Enterprise CSS theme & Plotly styling
├── pages_modules/                  # 11 modular Streamlit page renderers
└── tests/                          # Pytest unit & integration tests
```

---

## Setup & Launch Commands (Windows PowerShell)

```powershell
# 1. Clone the repository and navigate to project root
git clone https://github.com/swathikarunakaran11-bit/staywise-ai.git
cd staywise-ai

# 2. (Optional) Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run automated Pytest suite (29 unit & AppTest integration tests)
pytest -v

# 5. Launch the StayWise AI Streamlit app
streamlit run app.py
```

### Quick Public Demo Tunnel (Optional Local Sharing)

```powershell
# While Streamlit is running on port 8501:
cloudflared tunnel --url http://localhost:8501
```

---

## Verified Baseline Results (`data/raw/hotels.csv`)

- **Dataset Size:** 119,390 raw records → 119,209 validated records (1 negative ADR and 180 zero-guest rows removed; 31,994 exact duplicates flagged and retained by default; 0 invalid dates).
- **Chronological Split (765 feature-ready days):**
  - Train: `2015-07-29` to `2017-01-13` (535 days)
  - Validation: `2017-01-14` to `2017-05-08` (115 days)
  - Test: `2017-05-09` to `2017-08-31` (115 days)
- **Held-Out Test Metrics (All Hotels, Total Arrivals — `exclude_canceled=False`):**
  - **Naive Baseline (Lag-7):** MAE `44.87` | RMSE `57.69` | WAPE `25.19%` | sMAPE `24.05%`
  - **HistGradientBoostingRegressor:** MAE `31.83` | RMSE `41.33` | WAPE `17.87%` | sMAPE `17.39%`
  - **RandomForestRegressor (Selected):** MAE `31.62` | RMSE `42.12` | WAPE `17.75%` | sMAPE `17.38%`
- **Non-Canceled Arrivals Mode (`exclude_canceled=True`, 75,010 active bookings):**
  - **RandomForestRegressor:** Test MAE `17.25` | RMSE `21.98` | WAPE `16.18%` | sMAPE `15.86%`

*Scope Note: The dataset contains completed historical booking records, not live booking-curve pickup snapshots. Forecasts represent historical-pattern arrival estimates, not live pickup predictions.*

---

## Dataset Attribution

Primary dataset: **Hotel Booking Demand Dataset**, published by:

> Nuno Antonio, Ana de Almeida, and Luis Nunes (2019). *"Hotel booking demand datasets"*,
> *Data in Brief*, Volume 22, February 2019, Pages 41–49, Elsevier.
> DOI: `10.1016/j.dib.2018.11.126`
