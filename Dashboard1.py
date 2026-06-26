"""
app.py — Streamlit entry point for the Industrial Surface Anomaly Detector

Run:
    streamlit run app.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

from PIL import Image
import streamlit as st

# ── Project modules ───────────────────────────────────────────────────────────
from config   import CATEGORIES, SAMPLE_DIR
from database import init_db, load_history, get_stats
from utils    import bank_exists, load_threshold
from patchcore import run_inspection, build_memory_bank
from analytics import render_decision_pie, render_category_bar

# ── One-time DB init ──────────────────────────────────────────────────────────
init_db()


# ═════════════════════════════════════════════════════════════════════════════
# SAMPLE IMAGE HELPER
# ═════════════════════════════════════════════════════════════════════════════
_IMG_EXTS = {".jpg", ".jpeg", ".png"}

def get_sample_images(category: str) -> list[str]:
    """
    Return sorted list of image file paths under sample_images/<category>/.
    Falls back to the flat sample_images/ root if no subfolders exist.
    """
    cat_dir = os.path.join(SAMPLE_DIR, category)
    search_dir = cat_dir if os.path.isdir(cat_dir) else SAMPLE_DIR
    if not os.path.isdir(search_dir):
        return []
    return sorted(
        os.path.join(search_dir, f)
        for f in os.listdir(search_dir)
        if os.path.splitext(f)[1].lower() in _IMG_EXTS
    )

# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title = "Anomaly Detector",
    page_icon  = "🔍",
    layout     = "wide",
)

# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Inspection Status")
    stats = get_stats()

    st.metric("Total Inspected", stats["total_inspections"])

    c1, c2 = st.columns(2)
    c1.metric("Accepted", stats["accepted"])
    c2.metric("Rejected", stats["rejected"])

    st.metric("Reject Rate", f"{stats['reject_rate_pct']}%")
    st.metric("Avg Latency", f"{stats['avg_latency_ms']} ms")

    if stats["by_category"]:
        st.divider()
        st.subheader("By Category")
        for cat, count in stats["by_category"].items():
            st.write(f"**{cat}** → {count}")

    # ── Memory bank status ────────────────────────────────────────────────────
    st.divider()
    st.subheader("Memory Banks")
    for cat in CATEGORIES:
        if bank_exists(cat):
            thr = load_threshold(cat)
            st.success(f"✅ {cat}  (τ = {thr:.4f})")
        else:
            st.warning(f"⚠️ {cat}  — not trained")

    # ── Train panel ───────────────────────────────────────────────────────────
    with st.expander("🏋️ Train / Build Memory Bank"):
        train_cat   = st.selectbox("Category", CATEGORIES, key="sb_cat")
        train_files = st.file_uploader(
            "Upload GOOD (normal) images",
            type=["jpg", "jpeg", "png"],
            accept_multiple_files=True,
            key="sb_upload",
        )
        pct_slider = st.slider(
            "Threshold percentile", 70, 99, 90, key="sb_pct",
            help="Higher → stricter reject criterion",
        )

        if st.button(
            "Build Memory Bank", type="primary",
            key="sb_train", disabled=not train_files,
        ):
            imgs = [Image.open(f).convert("RGB") for f in train_files]
            info = build_memory_bank(imgs, train_cat, float(pct_slider))
            st.success(
                f"Done!  {info['vectors']:,} vectors · "
                f"threshold = {info['threshold']}"
            )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN  —  title
# ═════════════════════════════════════════════════════════════════════════════
st.title("Industrial Surface Anomaly Detector")
st.caption(
    "PatchCore · MVTec AD · No defect labels needed · "
    "bottle | capsule | metal_nut"
)

col1, col2 = st.columns([1, 1])

# ── LEFT: image source + trigger ─────────────────────────────────────────────
with col1:
    st.subheader("Upload Product Image")

    category = st.selectbox("Product Category", CATEGORIES)

    input_mode = st.radio(
        "Image source",
        ["📁 Upload my own", "🖼️ Use a sample image"],
        horizontal=True,
        label_visibility="collapsed",
    )

    img_bytes  = None
    img_name   = None
    preview_pil = None

    # ── Mode A: file upload ───────────────────────────────────────────────────
    if input_mode == "📁 Upload my own":
        uploaded = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
        if uploaded:
            img_bytes   = uploaded.getvalue()
            img_name    = uploaded.name
            preview_pil = Image.open(uploaded).convert("RGB")

    # ── Mode B: sample image picker ───────────────────────────────────────────
    else:
        samples = get_sample_images(category)

        if not samples:
            st.info(
                f"No sample images found for **{category}**.\n\n"
                f"Add images to `sample_images/{category}/` and restart the app."
            )
        else:
            # Thumbnail grid — 4 per row
            COLS = 4
            rows = [samples[i : i + COLS] for i in range(0, len(samples), COLS)]

            selected_path = st.session_state.get("selected_sample")

            for row in rows:
                thumb_cols = st.columns(len(row))
                for tc, path in zip(thumb_cols, row):
                    fname = os.path.basename(path)
                    thumb = Image.open(path).convert("RGB")
                    thumb.thumbnail((120, 120))
                    is_selected = (path == selected_path)
                    border = "3px solid #00e5ff" if is_selected else "2px solid transparent"
                    tc.markdown(
                        f'<div style="border:{border};border-radius:6px;padding:2px;">',
                        unsafe_allow_html=True,
                    )
                    tc.image(thumb, use_column_width=True)
                    if tc.button(fname[:12], key=f"smp_{path}", use_container_width=True):
                        st.session_state["selected_sample"] = path
                        st.rerun()
                    tc.markdown("</div>", unsafe_allow_html=True)

            # Load the selected sample
            selected_path = st.session_state.get("selected_sample")
            if selected_path and os.path.exists(selected_path):
                with open(selected_path, "rb") as f:
                    img_bytes = f.read()
                img_name    = os.path.basename(selected_path)
                preview_pil = Image.open(selected_path).convert("RGB")
            elif samples:
                st.caption("👆 Click a thumbnail to select it.")

    # ── Preview + inspect button ──────────────────────────────────────────────
    if preview_pil:
        st.image(preview_pil, caption=f"Selected: {img_name}", use_column_width=True)

        if st.button("🔍 Run Inspection", type="primary"):
            if not bank_exists(category):
                st.error(
                    f"No memory bank for **{category}**. "
                    "Open the **Train** panel in the sidebar first."
                )
            else:
                with st.spinner("Analysing …"):
                    result = run_inspection(img_bytes, img_name, category)
                st.session_state["result"]    = result
                st.session_state["input_img"] = img_bytes

# ── RIGHT: result display ─────────────────────────────────────────────────────
with col2:
    st.subheader("🧾 Inspection Result")

    if "result" in st.session_state:
        r = st.session_state["result"]

        if "error" in r:
            st.error(r["error"])
        else:
            decision = r["decision"]
            score    = r["score"]
            thresh   = r["threshold"]

            # Decision banner
            if decision == "REJECT":
                st.error(f"DEFECTIVE — REJECT  |  Score: {score}")
            else:
                st.success(f"GOOD — ACCEPT  |  Score: {score}")

            # Anomaly score progress bar
            bar_val = min(score / (thresh * 2 + 1e-9), 1.0)
            st.progress(
                bar_val,
                text=f"Anomaly score: {score:.4f}   (threshold: {thresh})",
            )

            # Heatmap overlay
            st.image(
                r["overlay_img"],
                caption="Anomaly heatmap — red = defect region",
                use_column_width=True,
            )

            st.caption(
                f"Category: {r['category']}  |  "
                f"Time: {r['process_ms']} ms  |  "
                f"ID: {r['inspection_id'][:8]}…"
            )

st.divider()

# ═════════════════════════════════════════════════════════════════════════════
# ANALYTICS
# ═════════════════════════════════════════════════════════════════════════════
df = load_history()

if len(df) > 0:
    st.subheader("📈 Analytics")
    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.write("**Decision Breakdown**")
        render_decision_pie(df)

    with chart_col2:
        st.write("**Inspections by Category**")
        render_category_bar(df)

# ═════════════════════════════════════════════════════════════════════════════
# HISTORY TABLE
# ═════════════════════════════════════════════════════════════════════════════
st.divider()
st.subheader("🗂️ Inspection History")

if len(df) > 0:
    df["score"]      = df["score"].round(4)
    df["process_ms"] = df["process_ms"].round(1)
    st.dataframe(
        df[["timestamp", "filename", "category", "score", "decision", "process_ms"]],
        use_container_width=True,
    )
else:
    st.info("No inspections yet. Upload an image and click Run Inspection.")