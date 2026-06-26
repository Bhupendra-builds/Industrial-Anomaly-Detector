"""
config.py — Central configuration for Industrial Anomaly Detector
"""

import os

# ── Directories ───────────────────────────────────────────────────────────────
RES_DIR    = "Anomaly_Requirement_files"
SAMPLE_DIR = "sample_images"
ASSETS_DIR = "assets"

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = os.path.join(RES_DIR, "inspection.db")

# ── Model / Inference ─────────────────────────────────────────────────────────
CATEGORIES    = ["metal_nut", "bottle", "capsule"]
IMG_SIZE      = 224
CORESET_RATIO = 0.10      # keep 10% of patches (saves memory)
MAX_BANK_SIZE = 50_000

# ── Threshold calibration default ─────────────────────────────────────────────
DEFAULT_THRESHOLD     = 0.5
DEFAULT_THRESHOLD_PCT = 90      # percentile used during training

# ── Heatmap overlay blending ──────────────────────────────────────────────────
OVERLAY_ALPHA_ORIG    = 0.55    # weight for original image
OVERLAY_ALPHA_HEAT    = 0.45    # weight for heatmap
HEATMAP_SIGMA         = 4       # gaussian blur sigma
SCORE_PERCENTILE      = 95      # anomaly score = Nth percentile of patch distances

# ── Ensure directories exist ──────────────────────────────────────────────────
os.makedirs(RES_DIR, exist_ok=True)
os.makedirs(SAMPLE_DIR, exist_ok=True)
os.makedirs(ASSETS_DIR, exist_ok=True)