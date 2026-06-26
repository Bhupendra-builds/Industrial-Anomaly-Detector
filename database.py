"""
database.py — SQLite read / write helpers for the Anomaly Detector
"""

import sqlite3
import pandas as pd
import streamlit as st

from config import DB_PATH


# ═════════════════════════════════════════════════════════════════════════════
# SCHEMA INIT
# ═════════════════════════════════════════════════════════════════════════════

def init_db() -> None:
    """Create the inspections table if it doesn't already exist."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS inspections (
            inspection_id  TEXT PRIMARY KEY,
            timestamp      TEXT,
            filename       TEXT,
            category       TEXT,
            score          REAL,
            threshold      REAL,
            decision       TEXT,
            process_ms     REAL
        )
    """)
    conn.commit()
    conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# WRITE
# ═════════════════════════════════════════════════════════════════════════════

def insert_inspection(record: dict) -> None:
    """
    Persist one inspection record.

    Expected keys: inspection_id, timestamp, filename, category,
                   score, threshold, decision, process_ms
    """
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR IGNORE INTO inspections VALUES (?,?,?,?,?,?,?,?)",
        (
            record["inspection_id"],
            record["timestamp"],
            record["filename"],
            record["category"],
            record["score"],
            record["threshold"],
            record["decision"],
            record["process_ms"],
        ),
    )
    conn.commit()
    conn.close()


# ═════════════════════════════════════════════════════════════════════════════
# READ
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data(ttl=5)
def load_history(limit: int = 50) -> pd.DataFrame:
    """Return the most recent `limit` inspection rows as a DataFrame."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df = pd.read_sql_query(
            f"SELECT * FROM inspections ORDER BY timestamp DESC LIMIT {limit}",
            conn,
        )
        conn.close()
        return df
    except Exception:
        return pd.DataFrame()


def get_stats() -> dict:
    """
    Aggregate statistics over all inspections.

    Returns a dict with keys:
        total_inspections, accepted, rejected,
        reject_rate_pct, avg_latency_ms, by_category
    """
    df = load_history(limit=10_000)

    if df.empty:
        return dict(
            total_inspections=0,
            accepted=0,
            rejected=0,
            reject_rate_pct=0.0,
            avg_latency_ms=0.0,
            by_category={},
        )

    total    = len(df)
    rejected = int((df["decision"] == "REJECT").sum())

    return dict(
        total_inspections = total,
        accepted          = total - rejected,
        rejected          = rejected,
        reject_rate_pct   = round(rejected / total * 100, 1),
        avg_latency_ms    = round(df["process_ms"].mean(), 1),
        by_category       = df["category"].value_counts().to_dict(),
    )