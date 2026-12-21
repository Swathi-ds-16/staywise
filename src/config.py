"""Configuration constants, paths, and domain definitions for StayWise AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = BASE_DIR / "data" / "raw" / "hotels.csv"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "demand_forecaster.joblib"
DB_PATH = BASE_DIR / "data" / "staywise.db"

APP_NAME = "StayWise AI"
APP_SUBTITLE = "Intelligent Hotel Revenue Optimization Platform"

# Required columns for compatible Hotel Booking Demand CSVs
REQUIRED_COLUMNS = [
    "hotel",
    "is_canceled",
    "lead_time",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "adr",
]

DATE_PART_COLUMNS = [
    "arrival_date_year",
    "arrival_date_month",
    "arrival_date_day_of_month",
]

MONTH_NAME_TO_NUM = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

# Enterprise UI color palette
PALETTE = {
    "navy": "#0F172A",
    "slate": "#1E293B",
    "muted": "#64748B",
    "teal": "#0D9488",
    "teal_light": "#CCFBF1",
    "amber": "#D97706",
    "amber_light": "#FEF3C7",
    "crimson": "#DC2626",
    "crimson_light": "#FEE2E2",
    "emerald": "#059669",
    "emerald_light": "#D1FAE5",
    "blue": "#2563EB",
    "bg": "#F8FAFC",
    "card": "#FFFFFF",
    "border": "#E2E8F0",
}

PRICING_STRATEGIES = {
    "Conservative": {
        "multiplier": 0.55,
        "default_max_adj_pct": 12.0,
        "description": "Dampened price adjustments to protect occupancy and guest price consistency.",
    },
    "Balanced": {
        "multiplier": 1.00,
        "default_max_adj_pct": 22.0,
        "description": "Standard symmetrical sensitivity to forecasted demand and occupancy.",
    },
    "Demand Responsive": {
        "multiplier": 1.40,
        "default_max_adj_pct": 35.0,
        "description": "Higher responsiveness to demand surges and low-demand periods within configured guardrails.",
    },
}

DEFAULT_SETTINGS = {
    "base_room_rate": "110.0",
    "min_room_rate": "55.0",
    "max_room_rate": "280.0",
    "default_strategy": "Balanced",
    "max_adjustment_pct": "22.0",
    "currency_symbol": "$",
}
