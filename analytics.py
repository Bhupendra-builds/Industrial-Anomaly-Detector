"""
analytics.py — Matplotlib chart helpers for the Analytics section
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


# ── Colour palettes ───────────────────────────────────────────────────────────
_DECISION_COLORS = {"REJECT": "#ff5e3a", "ACCEPT": "#34d399"}
_CATEGORY_COLORS = ["#00e5ff", "#fbbf24", "#a78bfa"]


def render_decision_pie(df: pd.DataFrame) -> None:
    """
    Pie chart of ACCEPT / REJECT breakdown.
    Renders directly into the active Streamlit column via st.pyplot.
    """
    if df.empty or "decision" not in df.columns:
        st.info("No data yet.")
        return

    counts = df["decision"].value_counts()
    colors = [_DECISION_COLORS.get(d, "#888") for d in counts.index]

    fig, ax = plt.subplots(figsize=(4, 3))
    ax.pie(
        counts.values,
        labels     = counts.index,
        colors     = colors,
        autopct    = "%1.1f%%",
        startangle = 90,
    )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_category_bar(df: pd.DataFrame) -> None:
    """
    Bar chart of inspection count per product category.
    Renders directly into the active Streamlit column via st.pyplot.
    """
    if df.empty or "category" not in df.columns:
        st.info("No data yet.")
        return

    counts = df["category"].value_counts()
    colors = _CATEGORY_COLORS[: len(counts)]

    fig, ax = plt.subplots(figsize=(5, 3))
    ax.bar(counts.index, counts.values, color=colors)
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", rotation=15)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_score_trend(df: pd.DataFrame) -> None:
    """
    Optional: line chart of anomaly scores over time (most recent 100 rows).
    Call from app.py if you want an extra chart in the analytics section.
    """
    if df.empty or "score" not in df.columns:
        st.info("No data yet.")
        return

    recent = df.sort_values("timestamp").tail(100)
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(range(len(recent)), recent["score"].values,
            color="#00e5ff", linewidth=1.5, marker="o", markersize=3)

    if "threshold" in recent.columns and not recent["threshold"].isna().all():
        ax.axhline(recent["threshold"].iloc[-1], color="#ff5e3a",
                   linestyle="--", linewidth=1, label="threshold")
        ax.legend()

    ax.set_xlabel("Inspection index (oldest → newest)")
    ax.set_ylabel("Anomaly score")
    ax.set_title("Score trend (last 100 inspections)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)