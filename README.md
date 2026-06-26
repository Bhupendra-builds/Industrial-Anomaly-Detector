# Industrial Surface Anomaly Detector

Unsupervised defect detection using **PatchCore** + **WideResNet-50-2**.  
No defect labels required — train only on *good* images.

---

## Project Structure

```
Industrial-Anomaly-Detector/
│
├── app.py          ← Streamlit UI + layout
├── patchcore.py    ← Backbone, feature extraction, inference, training
├── database.py     ← SQLite read / write helpers
├── analytics.py    ← Matplotlib chart renderers
├── config.py       ← Central constants (paths, model params)
├── utils.py        ← File-path helpers, threshold I/O
│
├── Anomaly_Requirement_files/
│      inspection.db              ← auto-created on first run
│      <category>_memory_bank.npy ← built from the Train panel
│      <category>_threshold.json  ← saved after training
│
├── sample_images/  ← drop test images here (optional)
├── assets/         ← static assets (optional)
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Launch the app
streamlit run app.py
```

---

## Workflow

### 1 — Train (build memory bank)
1. Open the **🏋️ Train / Build Memory Bank** expander in the sidebar.
2. Select a product category (`bottle`, `capsule`, `metal_nut`).
3. Upload several **good / normal** images (10–50 recommended).
4. Adjust the threshold percentile slider (default 90).
5. Click **Build Memory Bank** — features are extracted and saved to
   `Anomaly_Requirement_files/`.

> Training was originally done in Google Colab; the resulting `.npy` and
> `.json` files can be dropped directly into `Anomaly_Requirement_files/`
> without re-running training locally.

### 2 — Inspect
1. Select the matching product category.
2. Upload a test image.
3. Click **🔍 Run Inspection**.
4. View the decision banner, anomaly score bar, and heatmap overlay.

---

## Supported Categories

| Category   | MVTec class |
|------------|-------------|
| bottle     | bottle      |
| capsule    | capsule     |
| metal_nut  | metal_nut   |

Add more by extending `CATEGORIES` in `config.py`.

---

## How It Works

1. **Feature extraction** — images pass through WideResNet-50-2; layer2 and
   layer3 feature maps are concatenated to form 1 536-dim patch descriptors.
2. **Coreset subsampling** — 10 % of training patches are kept to bound
   memory and inference time.
3. **Nearest-neighbour scoring** — at test time, each patch's distance to its
   closest training patch is computed; the 95th percentile of the
   Gaussian-smoothed distance map is the anomaly score.
4. **Threshold** — calibrated as the Nth percentile of training-image scores
   (configurable via the sidebar slider).

---

## Configuration

All tuneable constants live in `config.py`:

| Constant         | Default | Description                          |
|------------------|---------|--------------------------------------|
| `CORESET_RATIO`  | 0.10    | Fraction of patches kept             |
| `MAX_BANK_SIZE`  | 50 000  | Hard cap on memory-bank vectors      |
| `HEATMAP_SIGMA`  | 4       | Gaussian blur applied to distance map|
| `SCORE_PERCENTILE`| 95     | Patch-distance percentile → score    |
| `OVERLAY_ALPHA_*`| 0.55/0.45| Heatmap blend weights              |
