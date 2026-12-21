"""Deterministic hotel KPI, inventory, revenue, and scenario calculations."""

from __future__ import annotations

from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


def compute_historical_booking_kpis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute factual historical booking metrics from the cleaned bookings dataset.

    Note: The Hotel Booking Demand dataset records reservations, not room inventory
    or confirmed rooms sold. Occupancy and RevPAR are NOT inferred from bookings alone.
    """
    if df is None or df.empty:
        return {
            "total_bookings": 0,
            "active_bookings": 0,
            "canceled_bookings": 0,
            "cancellation_rate_pct": 0.0,
            "mean_adr": 0.0,
            "median_adr": 0.0,
            "active_mean_adr": 0.0,
            "avg_stay_nights": 0.0,
            "avg_lead_time": 0.0,
            "estimated_booking_value": 0.0,
            "date_min": None,
            "date_max": None,
        }

    total_bookings = int(len(df))
    canceled_bookings = int((df["is_canceled"] == 1).sum())
    active_bookings = total_bookings - canceled_bookings
    cancellation_rate_pct = (canceled_bookings / total_bookings) * 100.0 if total_bookings > 0 else 0.0

    active_df = df[df["is_canceled"] == 0]
    mean_adr = float(df["adr"].mean())
    median_adr = float(df["adr"].median())
    active_mean_adr = float(active_df["adr"].mean()) if not active_df.empty else 0.0
    avg_stay_nights = float(df["total_nights"].mean()) if "total_nights" in df.columns else 0.0
    avg_lead_time = float(df["lead_time"].mean()) if "lead_time" in df.columns else 0.0

    if "estimated_booking_value" in df.columns:
        est_booking_value = float(df["estimated_booking_value"].sum())
    elif "total_nights" in df.columns:
        est_booking_value = float((active_df["adr"] * active_df["total_nights"].clip(lower=0)).sum())
    else:
        est_booking_value = 0.0

    date_min = df["arrival_date"].min() if "arrival_date" in df.columns else None
    date_max = df["arrival_date"].max() if "arrival_date" in df.columns else None

    return {
        "total_bookings": total_bookings,
        "active_bookings": active_bookings,
        "canceled_bookings": canceled_bookings,
        "cancellation_rate_pct": round(cancellation_rate_pct, 2),
        "mean_adr": round(mean_adr, 2),
        "median_adr": round(median_adr, 2),
        "active_mean_adr": round(active_mean_adr, 2),
        "avg_stay_nights": round(avg_stay_nights, 2),
        "avg_lead_time": round(avg_lead_time, 1),
        "estimated_booking_value": round(est_booking_value, 2),
        "date_min": date_min.strftime("%Y-%m-%d") if pd.notna(date_min) else None,
        "date_max": date_max.strftime("%Y-%m-%d") if pd.notna(date_max) else None,
    }


def compute_inventory_kpis(inventory_df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate Occupancy, ADR, and RevPAR strictly from valid inventory entries.

    Formulas:
    - Occupancy (%) = (rooms_sold / available_room_nights) * 100
    - ADR = room_revenue / rooms_sold (only when valid room_revenue and rooms_sold > 0)
    - RevPAR = room_revenue / available_room_nights (only when valid room_revenue and available_room_nights > 0)
    """
    if inventory_df is None or inventory_df.empty or not {"total_rooms", "rooms_sold"}.issubset(inventory_df.columns):
        return {
            "has_valid_inventory": False,
            "entry_count": 0,
            "total_available_room_nights": 0,
            "total_rooms_sold": 0,
            "occupancy_pct": None,
            "has_revenue_data": False,
            "total_room_revenue": None,
            "adr": None,
            "revpar": None,
        }

    valid = inventory_df[
        (inventory_df["total_rooms"] > 0)
        & (inventory_df["rooms_sold"] >= 0)
        & (inventory_df["rooms_sold"] <= inventory_df["total_rooms"])
    ].copy()

    if valid.empty:
        return {
            "has_valid_inventory": False,
            "entry_count": 0,
            "total_available_room_nights": 0,
            "total_rooms_sold": 0,
            "occupancy_pct": None,
            "has_revenue_data": False,
            "total_room_revenue": None,
            "adr": None,
            "revpar": None,
        }

    available_nights = int(valid["total_rooms"].sum())
    rooms_sold = int(valid["rooms_sold"].sum())
    occupancy_pct = (rooms_sold / available_nights) * 100.0 if available_nights > 0 else None

    rev_series = pd.to_numeric(valid.get("room_revenue"), errors="coerce")
    has_rev = rev_series.notna().any() and (rev_series.dropna() >= 0).all()

    total_revenue: Optional[float] = None
    adr: Optional[float] = None
    revpar: Optional[float] = None

    if has_rev:
        rev_valid = valid[rev_series.notna()].copy()
        rev_avail = int(rev_valid["total_rooms"].sum())
        rev_sold = int(rev_valid["rooms_sold"].sum())
        total_revenue = float(rev_series.dropna().sum())
        adr = round(total_revenue / rev_sold, 2) if rev_sold > 0 else None
        revpar = round(total_revenue / rev_avail, 2) if rev_avail > 0 else None

    return {
        "has_valid_inventory": True,
        "entry_count": int(len(valid)),
        "total_available_room_nights": available_nights,
        "total_rooms_sold": rooms_sold,
        "occupancy_pct": round(occupancy_pct, 2) if occupancy_pct is not None else None,
        "has_revenue_data": bool(has_rev),
        "total_room_revenue": round(total_revenue, 2) if total_revenue is not None else None,
        "adr": adr,
        "revpar": revpar,
    }


def aggregate_inventory_chart_data(inventory_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate inventory entries by date and room category using room-weighted occupancy (%)."""
    cols = ["entry_date", "room_category", "total_rooms", "rooms_sold", "occupancy_pct"]
    if (
        inventory_df is None
        or inventory_df.empty
        or not {"entry_date", "room_category", "total_rooms", "rooms_sold"}.issubset(inventory_df.columns)
    ):
        return pd.DataFrame(columns=cols)

    valid = inventory_df[
        (inventory_df["total_rooms"] > 0)
        & (inventory_df["rooms_sold"] >= 0)
        & (inventory_df["rooms_sold"] <= inventory_df["total_rooms"])
    ].copy()
    if valid.empty:
        return pd.DataFrame(columns=cols)

    agg = (
        valid.groupby(["entry_date", "room_category"], as_index=False)
        .agg(total_rooms=("total_rooms", "sum"), rooms_sold=("rooms_sold", "sum"))
        .sort_values(["entry_date", "room_category"])
    )
    agg["occupancy_pct"] = ((agg["rooms_sold"] / agg["total_rooms"]) * 100.0).round(2)
    return agg


def calculate_revenue_metrics(
    room_revenue: float,
    rooms_sold: int,
    available_room_nights: int,
) -> Dict[str, float]:
    """Compute exact ADR, RevPAR, and Occupancy (%) from validated inputs."""
    if available_room_nights <= 0:
        raise ValueError("Available room nights must be greater than 0.")
    if rooms_sold < 0:
        raise ValueError("Rooms sold cannot be negative.")
    if rooms_sold > available_room_nights:
        raise ValueError("Rooms sold cannot exceed available room nights.")
    if room_revenue < 0:
        raise ValueError("Room revenue cannot be negative.")

    occupancy = (rooms_sold / available_room_nights) * 100.0
    adr = (room_revenue / rooms_sold) if rooms_sold > 0 else 0.0
    revpar = room_revenue / available_room_nights

    return {
        "adr": round(float(adr), 2),
        "revpar": round(float(revpar), 2),
        "occupancy_pct": round(float(occupancy), 2),
    }


def simulate_revenue_scenario(
    room_price: float,
    expected_occupancy_pct: float,
    available_rooms: int,
    num_days: int,
    baseline_room_price: Optional[float] = None,
    baseline_occupancy_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Calculate simulated revenue under explicit user-provided assumptions."""
    if room_price < 0:
        raise ValueError("Room price cannot be negative.")
    if not (0.0 <= expected_occupancy_pct <= 100.0):
        raise ValueError("Expected occupancy must be between 0% and 100%.")
    if available_rooms <= 0:
        raise ValueError("Available rooms must be greater than 0.")
    if num_days <= 0:
        raise ValueError("Number of days must be greater than 0.")

    available_room_nights = available_rooms * num_days
    simulated_rooms_sold = available_room_nights * (expected_occupancy_pct / 100.0)
    simulated_revenue = simulated_rooms_sold * room_price
    simulated_revpar = simulated_revenue / available_room_nights

    result: Dict[str, Any] = {
        "available_room_nights": int(available_room_nights),
        "simulated_rooms_sold": round(float(simulated_rooms_sold), 1),
        "simulated_revenue": round(float(simulated_revenue), 2),
        "simulated_revpar": round(float(simulated_revpar), 2),
        "simulated_adr": round(float(room_price), 2),
        "expected_occupancy_pct": round(float(expected_occupancy_pct), 2),
        "is_simulation": True,
    }

    if baseline_room_price is not None and baseline_occupancy_pct is not None:
        if baseline_room_price < 0 or not (0.0 <= baseline_occupancy_pct <= 100.0):
            raise ValueError("Baseline scenario inputs must be valid.")
        base_sold = available_room_nights * (baseline_occupancy_pct / 100.0)
        base_rev = base_sold * baseline_room_price
        delta_rev = simulated_revenue - base_rev
        delta_pct = (delta_rev / base_rev * 100.0) if base_rev > 0 else 0.0
        result["baseline_revenue"] = round(float(base_rev), 2)
        result["simulated_revenue_delta"] = round(float(delta_rev), 2)
        result["simulated_revenue_delta_pct"] = round(float(delta_pct), 2)

    return result
