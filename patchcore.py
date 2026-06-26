"""
patchcore.py — PatchCore engine (WideResNet-50-2 backbone)

Responsibilities
----------------
* Load / cache the backbone
* Extract patch-level features from an image
* Build / update the coreset memory bank
* Run anomaly inference and return score + heatmap overlay
"""

import io
import time
import uuid
import datetime
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib.cm as cm
from scipy.ndimage import gaussian_filter
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
from sklearn.neighbors import NearestNeighbors

import streamlit as st

from config import (
    IMG_SIZE, CORESET_RATIO, MAX_BANK_SIZE,
    HEATMAP_SIGMA, SCORE_PERCENTILE,
    OVERLAY_ALPHA_ORIG, OVERLAY_ALPHA_HEAT,
)
from utils import bank_path, load_threshold, save_threshold
from database import insert_inspection, load_history


# ═════════════════════════════════════════════════════════════════════════════
# BACKBONE
# ═════════════════════════════════════════════════════════════════════════════

class _Backbone(nn.Module):
    """WideResNet-50-2 — returns (layer2, layer3) feature maps."""

    def __init__(self):
        super().__init__()
        b = models.wide_resnet50_2(
            weights=models.Wide_ResNet50_2_Weights.IMAGENET1K_V1
        )
        self.stem   = nn.Sequential(b.conv1, b.bn1, b.relu, b.maxpool)
        self.layer1 = b.layer1
        self.layer2 = b.layer2
        self.layer3 = b.layer3

    def forward(self, x):
        x  = self.stem(x)
        x  = self.layer1(x)
        f2 = self.layer2(x)          # [1,  512, 28, 28]
        f3 = self.layer3(f2)         # [1, 1024, 14, 14]
        return f2, f3


@st.cache_resource(show_spinner="Loading backbone … (first run only)")
def _get_backbone():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net = _Backbone().to(device).eval()
    return net, device


# ─── Image pre-processing ────────────────────────────────────────────────────
_TRANSFORM = T.Compose([
    T.Resize(256),
    T.CenterCrop(IMG_SIZE),
    T.ToTensor(),
    T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


# ═════════════════════════════════════════════════════════════════════════════
# FEATURE EXTRACTION
# ═════════════════════════════════════════════════════════════════════════════

def extract_features(img_pil: Image.Image):
    """
    Run a PIL image through the backbone.

    Returns
    -------
    patches : np.ndarray  shape [N, 1536]
    hw      : tuple       (H, W) — spatial grid dimensions
    """
    net, device = _get_backbone()
    t = _TRANSFORM(img_pil.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        f2, f3 = net(t)

    # Upsample layer3 to match layer2 spatial size, then concatenate
    f3_up = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
    feats = torch.cat([f2, f3_up], dim=1)       # [1, 1536, H, W]

    _, _, H, W = feats.shape
    patches = feats.permute(0, 2, 3, 1).reshape(-1, feats.shape[1])
    patches = patches.cpu().float().numpy()

    return patches, (H, W)


# ═════════════════════════════════════════════════════════════════════════════
# CORESET SUBSAMPLING
# ═════════════════════════════════════════════════════════════════════════════

def _coreset(patches: np.ndarray, ratio: float = CORESET_RATIO) -> np.ndarray:
    """Randomly subsample `ratio` fraction of patch vectors."""
    n = max(1, int(len(patches) * ratio))
    if len(patches) <= n:
        return patches
    idx = np.random.choice(len(patches), n, replace=False)
    return patches[idx]


# ═════════════════════════════════════════════════════════════════════════════
# MEMORY BANK  (cached per category)
# ═════════════════════════════════════════════════════════════════════════════

@st.cache_data(show_spinner=False)
def load_bank(category: str) -> np.ndarray | None:
    """Load the NumPy memory bank for `category`, or None if absent."""
    p = bank_path(category)
    if not __import__("os").path.exists(p):
        return None
    return np.load(p).astype(np.float32)


# ═════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═════════════════════════════════════════════════════════════════════════════

def run_inspection(img_bytes: bytes, filename: str, category: str) -> dict:
    """
    Full PatchCore inference pipeline for one image.

    Returns a dict with keys:
        inspection_id, timestamp, filename, category,
        score, threshold, decision, process_ms,
        overlay_img  (PIL.Image — heatmap blended with original)

    Or: {"error": "<message>"} when the memory bank is missing.
    """
    bank = load_bank(category)
    if bank is None:
        return {"error": f"No memory bank for '{category}'. Train first (sidebar)."}

    threshold = load_threshold(category)
    img_pil   = Image.open(io.BytesIO(img_bytes)).convert("RGB")

    # ── Feature extraction + NN distance ─────────────────────────────────────
    t0 = time.perf_counter()
    patches, (H, W) = extract_features(img_pil)

    nn_mdl = NearestNeighbors(
        n_neighbors=1, algorithm="brute", n_jobs=-1, metric="euclidean"
    )
    nn_mdl.fit(bank)
    dists, _ = nn_mdl.kneighbors(patches)
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    # ── Anomaly map → scalar score ────────────────────────────────────────────
    raw_map = dists.reshape(H, W).astype(np.float32)
    smooth  = gaussian_filter(raw_map, sigma=HEATMAP_SIGMA)
    score   = float(np.percentile(smooth, SCORE_PERCENTILE))

    # ── Heatmap overlay ───────────────────────────────────────────────────────
    orig = np.array(img_pil.resize((IMG_SIZE, IMG_SIZE)))
    norm = (smooth - smooth.min()) / (smooth.max() - smooth.min() + 1e-8)
    norm_up = np.array(
        Image.fromarray((norm * 255).astype(np.uint8)).resize(
            (IMG_SIZE, IMG_SIZE), Image.BILINEAR
        )
    ) / 255.0
    colored = (cm.inferno(norm_up)[:, :, :3] * 255).astype(np.uint8)
    overlay = Image.fromarray(
        (OVERLAY_ALPHA_ORIG * orig + OVERLAY_ALPHA_HEAT * colored).astype(np.uint8)
    )

    # ── Decision + persistence ────────────────────────────────────────────────
    decision  = "REJECT" if score > threshold else "ACCEPT"
    record    = dict(
        inspection_id = str(uuid.uuid4()),
        timestamp     = datetime.datetime.now().isoformat(timespec="seconds"),
        filename      = filename,
        category      = category,
        score         = round(score, 6),
        threshold     = round(threshold, 6),
        decision      = decision,
        process_ms    = elapsed_ms,
    )
    insert_inspection(record)
    load_history.clear()        # bust Streamlit cache so sidebar refreshes

    return dict(**record, overlay_img=overlay)


# ═════════════════════════════════════════════════════════════════════════════
# TRAINING  (build / update memory bank)
# ═════════════════════════════════════════════════════════════════════════════

def build_memory_bank(
    images: list,
    category: str,
    threshold_pct: float = 90.0,
) -> dict:
    """
    Extract features from `images`, build coreset, calibrate threshold.

    Parameters
    ----------
    images        : list of PIL.Image (normal / good samples only)
    category      : one of CATEGORIES
    threshold_pct : percentile of training scores used as the reject threshold

    Returns
    -------
    dict with keys: vectors (int), images (int), threshold (float)
    """
    all_patches: list = []
    all_hw:      list = []          # store spatial dims for reuse in calibration
    bar = st.progress(0, text="Extracting features …")

    for i, img in enumerate(images):
        p, hw = extract_features(img)
        all_patches.append(p)
        all_hw.append(hw)           # cache — avoids second backbone forward pass
        bar.progress(
            (i + 1) / len(images),
            text=f"Feature extraction {i + 1}/{len(images)} …",
        )

    combined = np.vstack(all_patches).astype(np.float32)

    # Merge with existing bank if present
    existing_path = bank_path(category)
    if __import__("os").path.exists(existing_path):
        existing = np.load(existing_path).astype(np.float32)
        combined = np.vstack([existing, combined])

    # Subsample to coreset, then hard-cap
    combined = _coreset(combined)
    if len(combined) > MAX_BANK_SIZE:
        idx = np.random.choice(len(combined), MAX_BANK_SIZE, replace=False)
        combined = combined[idx]

    np.save(bank_path(category), combined)

    # ── Calibrate threshold — reuse already-extracted features ───────────────
    bar.progress(1.0, text="Calibrating threshold …")
    # brute-force is faster than ball_tree for 1536-dim vectors
    nn_mdl = NearestNeighbors(n_neighbors=1, algorithm="brute", n_jobs=-1)
    nn_mdl.fit(combined)

    scores = []
    for patches, (H, W) in zip(all_patches, all_hw):   # no backbone call here
        d, _ = nn_mdl.kneighbors(patches)
        side  = int(len(patches) ** 0.5 + 0.5)
        sm    = gaussian_filter(d.reshape(side, -1), sigma=HEATMAP_SIGMA)
        scores.append(float(np.percentile(sm, SCORE_PERCENTILE)))

    thresh = float(np.percentile(scores, threshold_pct))
    save_threshold(category, thresh)

    # Invalidate caches so the new bank is picked up immediately
    load_bank.clear()
    bar.empty()

    return dict(
        vectors   = len(combined),
        images    = len(images),
        threshold = round(thresh, 6),
    )