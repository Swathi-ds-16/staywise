"""SQLite persistence layer for StayWise AI."""

from __future__ import annotations

from contextlib import contextmanager
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import pandas as pd

from src.config import DB_PATH, DEFAULT_SETTINGS


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def get_connection(db_path: Path = DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory enabled."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


@contextmanager
def _managed_connection(db_path: Path = DB_PATH) -> Iterator[sqlite3.Connection]:
    """Yield a SQLite connection that commits on success and always closes cleanly."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH) -> None:
    """Create application tables and seed default user settings if missing."""
    with _managed_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS inventory_entries (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                entry_date TEXT NOT NULL,
                hotel_name TEXT NOT NULL,
                room_category TEXT NOT NULL,
                total_rooms INTEGER NOT NULL CHECK(total_rooms > 0),
                rooms_sold INTEGER NOT NULL CHECK(rooms_sold >= 0 AND rooms_sold <= total_rooms),
                room_revenue REAL DEFAULT NULL,
                notes TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS pricing_recommendations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                target_date TEXT NOT NULL,
                hotel_name TEXT NOT NULL,
                room_category TEXT NOT NULL,
                base_price REAL NOT NULL,
                recommended_price REAL NOT NULL,
                pct_adjustment REAL NOT NULL,
                strategy TEXT NOT NULL,
                demand_level TEXT NOT NULL,
                forecasted_demand REAL NOT NULL,
                occupancy_pct REAL DEFAULT NULL,
                reason TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS user_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS forecast_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                model_name TEXT NOT NULL,
                hotel_filter TEXT NOT NULL,
                horizon_days INTEGER NOT NULL,
                target_date TEXT NOT NULL,
                predicted_bookings REAL NOT NULL,
                lower_estimate REAL NOT NULL,
                upper_estimate REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TRIGGER IF NOT EXISTS prevent_duplicate_inventory_insert
            BEFORE INSERT ON inventory_entries
            WHEN EXISTS (
                SELECT 1 FROM inventory_entries
                WHERE TRIM(entry_date) = TRIM(NEW.entry_date)
                  AND LOWER(TRIM(hotel_name)) = LOWER(TRIM(NEW.hotel_name))
                  AND LOWER(TRIM(room_category)) = LOWER(TRIM(NEW.room_category))
            )
            BEGIN
                SELECT RAISE(ABORT, 'Duplicate inventory entry for same date, hotel, and room category.');
            END;
            """
        )
        for key, value in DEFAULT_SETTINGS.items():
            cur.execute(
                """
                INSERT OR IGNORE INTO user_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, ?)
                """,
                (key, value, _utc_now()),
            )
        conn.commit()


# --- Inventory Entries ---

def add_inventory_entry(
    entry_date: str,
    hotel_name: str,
    room_category: str,
    total_rooms: int,
    rooms_sold: int,
    room_revenue: Optional[float] = None,
    notes: str = "",
    db_path: Path = DB_PATH,
    allow_duplicate: bool = False,
    replace_existing: bool = False,
) -> int:
    """Validate and insert (or optionally replace) an inventory entry. Raises ValueError on invalid/duplicate inputs."""
    norm_date = str(entry_date or "").strip()
    norm_hotel = str(hotel_name or "").strip()
    norm_cat = str(room_category or "").strip()

    if not norm_date:
        raise ValueError("Inventory date is required.")
    if not norm_hotel:
        raise ValueError("Hotel name is required.")
    if not norm_cat:
        raise ValueError("Room category is required.")
    if int(total_rooms) <= 0:
        raise ValueError("Total available rooms must be greater than 0.")
    if int(rooms_sold) < 0:
        raise ValueError("Rooms sold cannot be negative.")
    if int(rooms_sold) > int(total_rooms):
        raise ValueError("Rooms sold cannot exceed total available rooms.")
    if room_revenue is not None and float(room_revenue) < 0:
        raise ValueError("Room revenue cannot be negative.")

    rev_val = None if room_revenue is None else float(room_revenue)
    notes_val = str(notes or "").strip()

    with _managed_connection(db_path) as conn:
        cur = conn.cursor()
        existing = cur.execute(
            """
            SELECT id FROM inventory_entries
            WHERE TRIM(entry_date) = ?
              AND LOWER(TRIM(hotel_name)) = LOWER(?)
              AND LOWER(TRIM(room_category)) = LOWER(?)
            ORDER BY id ASC LIMIT 1
            """,
            (norm_date, norm_hotel, norm_cat),
        ).fetchone()

        if existing is not None:
            if replace_existing:
                cur.execute(
                    """
                    UPDATE inventory_entries
                    SET entry_date = ?, hotel_name = ?, room_category = ?,
                        total_rooms = ?, rooms_sold = ?, room_revenue = ?, notes = ?, created_at = ?
                    WHERE id = ?
                    """,
                    (
                        norm_date,
                        norm_hotel,
                        norm_cat,
                        int(total_rooms),
                        int(rooms_sold),
                        rev_val,
                        notes_val,
                        _utc_now(),
                        int(existing["id"]),
                    ),
                )
                return int(existing["id"])
            if not allow_duplicate:
                raise ValueError(
                    f"Duplicate entry prevented: an inventory record already exists for "
                    f"{norm_hotel} – {norm_cat} on {norm_date} (ID #{existing['id']}). "
                    f"Check 'Overwrite existing record' to update it, or delete the existing entry first."
                )

        try:
            cur.execute(
                """
                INSERT INTO inventory_entries
                (entry_date, hotel_name, room_category, total_rooms, rooms_sold, room_revenue, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    norm_date,
                    norm_hotel,
                    norm_cat,
                    int(total_rooms),
                    int(rooms_sold),
                    rev_val,
                    notes_val,
                    _utc_now(),
                ),
            )
        except sqlite3.IntegrityError as exc:
            raise ValueError(
                f"Duplicate entry prevented by database constraint for {norm_hotel} – {norm_cat} on {norm_date}."
            ) from exc
        return int(cur.lastrowid)


def get_inventory_entries(
    hotel_name: Optional[str] = None, db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Fetch inventory entries ordered by entry_date descending."""
    with _managed_connection(db_path) as conn:
        if hotel_name and hotel_name != "All Hotels":
            df = pd.read_sql_query(
                "SELECT * FROM inventory_entries WHERE hotel_name = ? ORDER BY entry_date DESC, id DESC",
                conn,
                params=(hotel_name,),
            )
        else:
            df = pd.read_sql_query(
                "SELECT * FROM inventory_entries ORDER BY entry_date DESC, id DESC",
                conn,
            )
    return df


def delete_inventory_entry(entry_id: int, db_path: Path = DB_PATH) -> None:
    """Delete an inventory entry by id."""
    with _managed_connection(db_path) as conn:
        conn.execute("DELETE FROM inventory_entries WHERE id = ?", (int(entry_id),))
        conn.commit()


# --- Pricing Recommendations ---

def save_pricing_recommendation(
    target_date: str,
    hotel_name: str,
    room_category: str,
    base_price: float,
    recommended_price: float,
    pct_adjustment: float,
    strategy: str,
    demand_level: str,
    forecasted_demand: float,
    occupancy_pct: Optional[float],
    reason: str,
    db_path: Path = DB_PATH,
) -> int:
    """Persist a pricing recommendation record."""
    with _managed_connection(db_path) as conn:
        cur = conn.cursor()
        cur.execute(
            """
            INSERT INTO pricing_recommendations
            (target_date, hotel_name, room_category, base_price, recommended_price,
             pct_adjustment, strategy, demand_level, forecasted_demand, occupancy_pct, reason, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                str(target_date),
                str(hotel_name),
                str(room_category),
                float(base_price),
                float(recommended_price),
                float(pct_adjustment),
                str(strategy),
                str(demand_level),
                float(forecasted_demand),
                None if occupancy_pct is None else float(occupancy_pct),
                str(reason),
                _utc_now(),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


def get_pricing_recommendations(
    limit: int = 200, db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Retrieve saved pricing recommendations."""
    with _managed_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM pricing_recommendations ORDER BY id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )


# --- User Settings ---

def get_user_settings(db_path: Path = DB_PATH) -> Dict[str, str]:
    """Return all user settings as a dictionary."""
    with _managed_connection(db_path) as conn:
        rows = conn.execute("SELECT setting_key, setting_value FROM user_settings").fetchall()
    settings = dict(DEFAULT_SETTINGS)
    for row in rows:
        settings[row["setting_key"]] = row["setting_value"]
    return settings


def update_user_settings(updates: Dict[str, Any], db_path: Path = DB_PATH) -> None:
    """Upsert user settings."""
    now = _utc_now()
    with _managed_connection(db_path) as conn:
        for key, val in updates.items():
            conn.execute(
                """
                INSERT INTO user_settings (setting_key, setting_value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(setting_key) DO UPDATE SET
                    setting_value = excluded.setting_value,
                    updated_at = excluded.updated_at
                """,
                (str(key), str(val), now),
            )
        conn.commit()


# --- Forecast Records ---

def save_forecast_records(
    forecast_df: pd.DataFrame,
    model_name: str,
    hotel_filter: str,
    horizon_days: int,
    db_path: Path = DB_PATH,
) -> str:
    """Save a batch of forecast rows into SQLite and return the run_id."""
    if forecast_df.empty:
        raise ValueError("Cannot save an empty forecast dataframe.")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S")
    now = _utc_now()
    rows: List[tuple] = []
    for _, row in forecast_df.iterrows():
        rows.append(
            (
                run_id,
                model_name,
                hotel_filter,
                int(horizon_days),
                str(pd.to_datetime(row["target_date"]).strftime("%Y-%m-%d")),
                float(row["predicted_bookings"]),
                float(row["lower_estimate"]),
                float(row["upper_estimate"]),
                now,
            )
        )
    with _managed_connection(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO forecast_records
            (run_id, model_name, hotel_filter, horizon_days, target_date,
             predicted_bookings, lower_estimate, upper_estimate, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.commit()
    return run_id


def get_forecast_records(limit: int = 300, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Return saved forecast records ordered newest run first."""
    with _managed_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM forecast_records ORDER BY id DESC LIMIT ?",
            conn,
            params=(int(limit),),
        )
