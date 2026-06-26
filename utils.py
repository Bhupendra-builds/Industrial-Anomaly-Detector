"""
utils.py — Shared file-path helpers and threshold persistence
"""

import os
import json

from config import RES_DIR, DEFAULT_THRESHOLD


# ═════════════════════════════════════════════════════════════════════════════
# PATH HELPERS
# ═════════════════════════════════════════════════════════════════════════════

def bank_path(category: str) -> str:
    """Absolute path to the NumPy memory-bank file for `category`."""
    return os.path.join(RES_DIR, f"{category}_memory_bank.npy")


def threshold_path(category: str) -> str:
    """Absolute path to the JSON threshold file for `category`."""
    return os.path.join(RES_DIR, f"{category}_threshold.json")


def bank_exists(category: str) -> bool:
    """Return True if a trained memory bank exists for `category`."""
    return os.path.exists(bank_path(category))


# ═════════════════════════════════════════════════════════════════════════════
# THRESHOLD I/O
# ═════════════════════════════════════════════════════════════════════════════

def load_threshold(category: str) -> float:
    """
    Load the saved anomaly threshold for `category`.
    Falls back to DEFAULT_THRESHOLD if no file exists.
    """
    p = threshold_path(category)
    if not os.path.exists(p):
        return DEFAULT_THRESHOLD
    with open(p) as f:
        return float(json.load(f)["threshold"])


def save_threshold(category: str, value: float) -> None:
    """Persist `value` as the anomaly threshold for `category`."""
    with open(threshold_path(category), "w") as f:
        json.dump({"threshold": round(float(value), 6)}, f)