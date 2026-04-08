"""
app.py — Streamlit dashboard for Pure Mathematical Edge Detection.

Run with:
    streamlit run app.py
"""

import io
import warnings

import numpy as np
import streamlit as st
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")

# Project imports
from detectors.core import (
    normalize,
    roberts_edge,
    prewitt_edge,
    sobel_edge,
    log_edge,
    canny_edge,
)

# ─────────────────────────────────────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Edge Detection Lab",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — dark premium look
# ─────────────────────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ── Base ── */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    .main { background: #0f0f1a; }
    section[data-testid="stSidebar"] { background: #12121f; }

    /* ── Titles ── */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #a78bfa, #60a5fa, #34d399);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
        margin-bottom: 0.25rem;
    }
    .hero-sub {
        font-size: 1.05rem;
        color: #94a3b8;
        margin-bottom: 1.5rem;
    }
    .section-header {
        font-size: 1.25rem;
        font-weight: 700;
        color: #c4b5fd;
        border-left: 4px solid #7c3aed;
        padding-left: 0.6rem;
        margin: 1.2rem 0 0.6rem 0;
    }

    /* ── Cards ── */
    .metric-card {
        background: linear-gradient(135deg, #1e1e30, #252540);
        border: 1px solid #2d2d50;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        text-align: center;
    }
    .metric-label {
        font-size: 0.78rem;
        color: #64748b;
        text-transform: uppercase;
        letter-spacing: 0.07em;
    }
    .metric-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #e2e8f0;
    }
    .metric-unit {
        font-size: 0.8rem;
        color: #94a3b8;
    }

    /* ── Chips ── */
    .operator-chip {
        display: inline-block;
        background: #312e81;
        color: #c4b5fd;
        border-radius: 999px;
        padding: 0.2rem 0.8rem;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }

    /* ── Streamlit overrides ── */
    .stButton > button {
        background: linear-gradient(135deg, #7c3aed, #2563eb);
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        padding: 0.4rem 1.2rem;
        transition: opacity 0.2s;
    }
    .stButton > button:hover { opacity: 0.85; }

    div[data-testid="stImage"] > img {
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib style helper
# ─────────────────────────────────────────────────────────────────────────────
def _mpl_dark():
    plt.rcParams.update({
        "figure.facecolor": "#0f0f1a",
        "axes.facecolor":   "#1a1a2e",
        "axes.titlecolor":  "white",
        "axes.labelcolor":  "#aaaaaa",
        "xtick.color":      "#555555",
        "ytick.color":      "#555555",
        "text.color":       "white",
    })


def fig_to_pil(fig) -> Image.Image:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", dpi=110, facecolor=fig.get_facecolor())
    buf.seek(0)
    return Image.open(buf)


# ─────────────────────────────────────────────────────────────────────────────
# Image loading
# ─────────────────────────────────────────────────────────────────────────────
def make_synthetic_image(h: int = 256, w: int = 256) -> np.ndarray:
    arr = np.zeros((h, w), dtype=np.uint8)
    arr[50:200, 50:200] = 180
    arr[80:170, 80:170] = 80
    arr[110:140, 30:230] = 220
    return arr


def load_image(file_obj) -> np.ndarray:
    """Load image from a file-like object (upload or camera) into a float64 grayscale array."""
    if file_obj is None:
        return make_synthetic_image().astype(np.float64) / 255.0
    img = Image.open(file_obj).convert("L")
    return np.array(img, dtype=np.float64) / 255.0


# ─────────────────────────────────────────────────────────────────────────────
# Sidebar — controls
# ─────────────────────────────────────────────────────────────────────────────
def sidebar_controls():
    st.sidebar.markdown("## 🔬 Edge Detection Lab")
    st.sidebar.markdown("---")

    # ── Image source ─────────────────────────────────────────────────────────
    st.sidebar.markdown("### 🖼️ Image Source")
    source_mode = st.sidebar.radio(
        "Input method",
        ("📁 Upload file", "📷 Live camera", "🧪 Synthetic test image"),
        index=0,
        help="Choose where to get the image from.",
    )

    uploaded    = None
    camera_img  = None

    if source_mode == "📁 Upload file":
        uploaded = st.sidebar.file_uploader(
            "Upload a grayscale / color image",
            type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
            help="Supports PNG, JPG, BMP, TIFF.",
        )
    elif source_mode == "📷 Live camera":
        st.sidebar.markdown(
            "<small style='color:#94a3b8'>Allow browser camera access when prompted.</small>",
            unsafe_allow_html=True,
        )
        camera_img = st.sidebar.camera_input(
            "Take a photo",
            help="Click the shutter button to capture a frame.",
        )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 🎛️ Operator Selection")

    operators = {
        "Roberts Cross": st.sidebar.checkbox("Roberts Cross", value=True),
        "Prewitt":       st.sidebar.checkbox("Prewitt",       value=True),
        "Sobel":         st.sidebar.checkbox("Sobel",         value=True),
        "LoG":           st.sidebar.checkbox("LoG (Laplacian of Gaussian)", value=True),
        "Canny":         st.sidebar.checkbox("Canny",         value=True),
    }

    st.sidebar.markdown("---")

    # ── Prewitt / Sobel direction ──────────────────────────────────────────
    st.sidebar.markdown("### 🧭 Gradient Direction")
    direction = st.sidebar.radio(
        "Display",
        ("Combined magnitude", "Gx only (horizontal)", "Gy only (vertical)"),
        index=0,
        help="Choose which gradient component to visualise for Roberts / Prewitt / Sobel.",
    )

    st.sidebar.markdown("---")

    # ── LoG params ────────────────────────────────────────────────────────
    st.sidebar.markdown("### 📐 LoG Parameters")
    log_sigma = st.sidebar.slider(
        "Gaussian sigma (σ)", 0.5, 5.0, 1.0, 0.5,
        help="Controls Gaussian smoothing before the Laplacian step. Larger → blurrier, fewer false edges.",
    )
    log_ksize = st.sidebar.select_slider(
        "Gaussian kernel size", options=[3, 5, 7, 9, 11, 13, 15], value=9,
        help="Odd size for the Gaussian kernel.",
    )

    st.sidebar.markdown("---")

    # ── Canny params ─────────────────────────────────────────────────────
    st.sidebar.markdown("### 🔮 Canny Parameters")
    canny_sigma = st.sidebar.slider(
        "Gaussian sigma (σ)", 0.3, 4.0, 1.0, 0.1, key="canny_sigma",
        help="Smoothing before gradient computation.",
    )
    canny_low = st.sidebar.slider(
        "Low threshold ratio", 0.01, 0.5, 0.05, 0.01, key="canny_low",
        help="Pixels below this × high_thresh are suppressed.",
    )
    canny_high = st.sidebar.slider(
        "High threshold ratio", 0.05, 1.0, 0.15, 0.01, key="canny_high",
        help="Pixels above max_gradient × this are definite edges.",
    )

    st.sidebar.markdown("---")

    # ── Display options ──────────────────────────────────────────────────
    st.sidebar.markdown("### 🎨 Display")
    colormap = st.sidebar.selectbox(
        "Colormap for magnitude maps",
        ("hot", "inferno", "plasma", "viridis", "magma", "gray"),
        index=0,
        help="Color map used for gradient magnitude images.",
    )
    show_quant = st.sidebar.checkbox(
        "Show quantitative analysis", value=True,
        help="Display edge-density bar chart at the bottom.",
    )
    edge_threshold = st.sidebar.slider(
        "Edge density threshold (normalized magnitude)",
        0.01, 0.5, 0.10, 0.01,
        help="Normalized gradient values > this are counted as edges (for stats).",
    )

    return dict(
        uploaded=uploaded,
        camera_img=camera_img,
        source_mode=source_mode,
        operators=operators,
        direction=direction,
        log_sigma=log_sigma,
        log_ksize=log_ksize,
        canny_sigma=canny_sigma,
        canny_low=canny_low,
        canny_high=canny_high,
        colormap=colormap,
        show_quant=show_quant,
        edge_threshold=edge_threshold,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Single-operator display panel
# ─────────────────────────────────────────────────────────────────────────────
def show_operator_panel(name: str, results: dict, cfg: dict, total_pixels: int):
    """Render one operator's results as an expandable panel."""
    cmap = cfg["colormap"]
    dir_ = cfg["direction"]
    thr  = cfg["edge_threshold"]

    with st.expander(f"📊 {name}", expanded=True):
        _mpl_dark()

        if name == "Roberts Cross":
            Gx, Gy, mag = results["roberts"]
            if dir_ == "Gx only (horizontal)":
                disp, dtitle = normalize(Gx), "Gx (diagonal ↘)"
            elif dir_ == "Gy only (vertical)":
                disp, dtitle = normalize(Gy), "Gy (diagonal ↙)"
            else:
                disp, dtitle = normalize(mag), "Gradient Magnitude"

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle("Roberts Cross Operator", fontsize=13, y=1.02)
            for ax, (data, cm, title) in zip(axes, [
                (results["image"], "gray", "Original"),
                (disp,             cmap,  dtitle),
                (normalize(mag),   cmap,  "Gradient Magnitude"),
            ]):
                ax.imshow(data, cmap=cm, vmin=0, vmax=1)
                ax.set_title(title, fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
            mg   = float(normalize(mag).mean() * 100)
            _stats_row(dens, mg, "Max gradient", float(mag.max()))

        elif name == "Prewitt":
            Gx, Gy, mag, ang = results["prewitt"]
            if dir_ == "Gx only (horizontal)":
                disp, dtitle = normalize(Gx), "Gx (vertical edges)"
            elif dir_ == "Gy only (vertical)":
                disp, dtitle = normalize(Gy), "Gy (horizontal edges)"
            else:
                disp, dtitle = normalize(mag), "Gradient Magnitude"

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle("Prewitt Operator", fontsize=13, y=1.02)
            for ax, (data, cm, title) in zip(axes, [
                (results["image"], "gray", "Original"),
                (disp,             cmap,  dtitle),
                (normalize(mag),   cmap,  "Gradient Magnitude"),
            ]):
                ax.imshow(data, cmap=cm, vmin=0, vmax=1)
                ax.set_title(title, fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
            mg   = float(normalize(mag).mean() * 100)
            _stats_row(dens, mg, "Mean angle (°)", float(ang.mean()))

        elif name == "Sobel":
            Gx, Gy, mag, ang = results["sobel"]
            if dir_ == "Gx only (horizontal)":
                disp, dtitle = normalize(Gx), "Gx (vertical edges)"
            elif dir_ == "Gy only (vertical)":
                disp, dtitle = normalize(Gy), "Gy (horizontal edges)"
            else:
                disp, dtitle = normalize(mag), "Gradient Magnitude"

            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle("Sobel Operator", fontsize=13, y=1.02)
            for ax, (data, cm, title) in zip(axes, [
                (results["image"], "gray", "Original"),
                (disp,             cmap,  dtitle),
                (normalize(mag),   cmap,  "Gradient Magnitude"),
            ]):
                ax.imshow(data, cmap=cm, vmin=0, vmax=1)
                ax.set_title(title, fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
            mg   = float(normalize(mag).mean() * 100)
            _stats_row(dens, mg, "Mean angle (°)", float(ang.mean()))

        elif name == "LoG":
            log_resp, zero_cross = results["log"]
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle("Laplacian of Gaussian (LoG)", fontsize=13, y=1.02)
            for ax, (data, cm, title) in zip(axes, [
                (results["image"],           "gray", "Original"),
                (normalize(log_resp),        cmap,  "LoG Response"),
                (zero_cross.astype(np.float32), "gray", "Zero Crossings"),
            ]):
                ax.imshow(data, cmap=cm, vmin=0, vmax=1)
                ax.set_title(title, fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            dens = float(zero_cross.sum()) / total_pixels * 100
            mg   = float(normalize(log_resp).mean() * 100)
            _stats_row(dens, mg, "Max |LoG|", float(abs(log_resp).max()))

        elif name == "Canny":
            final, mag = results["canny"]
            fig, axes = plt.subplots(1, 3, figsize=(14, 4))
            fig.suptitle("Canny Edge Detector", fontsize=13, y=1.02)
            for ax, (data, cm, title) in zip(axes, [
                (results["image"],                  "gray", "Original"),
                (normalize(mag),                     cmap,  "Gradient Magnitude"),
                (final.astype(np.float32) / 255.0,  "gray", "Canny Edges"),
            ]):
                ax.imshow(data, cmap=cm, vmin=0, vmax=1)
                ax.set_title(title, fontsize=11)
                ax.axis("off")
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

            dens = float(final.sum()) / total_pixels / 255 * 100
            mg   = float(normalize(mag).mean() * 100)
            _stats_row(dens, mg, "Max gradient", float(mag.max()))


def _stats_row(edge_dens: float, mean_grad: float, extra_label: str, extra_val: float):
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Edge Density</div>'
            f'<div class="metric-value">{edge_dens:.2f}<span class="metric-unit"> %</span></div></div>',
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">Mean Gradient ×100</div>'
            f'<div class="metric-value">{mean_grad:.2f}</div></div>',
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            f'<div class="metric-card"><div class="metric-label">{extra_label}</div>'
            f'<div class="metric-value">{extra_val:.3f}</div></div>',
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Comparison + quantitative analysis
# ─────────────────────────────────────────────────────────────────────────────
def show_comparison(results: dict, active_ops: list, cfg: dict, total_pixels: int):
    _mpl_dark()
    cmap      = cfg["colormap"]
    thr       = cfg["edge_threshold"]
    n         = len(active_ops) + 1          # +1 for original
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    fig.suptitle("All Selected Operators — Comparison", fontsize=13, y=1.02)

    panels = [("Original", results["image"], "gray")]
    for op in active_ops:
        if op == "Roberts Cross":
            panels.append(("Roberts Cross", normalize(results["roberts"][2]), cmap))
        elif op == "Prewitt":
            panels.append(("Prewitt",       normalize(results["prewitt"][2]), cmap))
        elif op == "Sobel":
            panels.append(("Sobel",         normalize(results["sobel"][2]),   cmap))
        elif op == "LoG":
            panels.append(("LoG (ZC)",      results["log"][1].astype(np.float32), "gray"))
        elif op == "Canny":
            panels.append(("Canny",         results["canny"][0].astype(np.float32)/255.0, "gray"))

    for ax, (title, data, cm) in zip(axes, panels):
        ax.imshow(data, cmap=cm, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_quantitative(results: dict, active_ops: list, cfg: dict, total_pixels: int):
    _mpl_dark()
    thr = cfg["edge_threshold"]

    rows = []
    if "Roberts Cross" in active_ops:
        mag  = results["roberts"][2]
        dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
        mg   = float(normalize(mag).mean() * 100)
        rows.append(("Roberts Cross", dens, mg))
    if "Prewitt" in active_ops:
        mag  = results["prewitt"][2]
        dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
        mg   = float(normalize(mag).mean() * 100)
        rows.append(("Prewitt", dens, mg))
    if "Sobel" in active_ops:
        mag  = results["sobel"][2]
        dens = float((normalize(mag) > thr).sum()) / total_pixels * 100
        mg   = float(normalize(mag).mean() * 100)
        rows.append(("Sobel", dens, mg))
    if "LoG" in active_ops:
        log_resp, zero_cross = results["log"]
        dens = float(zero_cross.sum()) / total_pixels * 100
        mg   = float(normalize(log_resp).mean() * 100)
        rows.append(("LoG", dens, mg))
    if "Canny" in active_ops:
        final, mag = results["canny"]
        dens = float(final.sum()) / total_pixels / 255 * 100
        mg   = float(normalize(mag).mean() * 100)
        rows.append(("Canny", dens, mg))

    if not rows:
        return

    operators, densities, mean_grads = zip(*rows)
    x = np.arange(len(operators))
    w = 0.35

    fig, ax = plt.subplots(figsize=(max(8, 2 * len(operators) + 2), 5))
    b1 = ax.bar(x - w/2, densities,  w, label="Edge Density (%)",   color="#4fc3f7", alpha=0.85)
    b2 = ax.bar(x + w/2, mean_grads, w, label="Mean Gradient ×100", color="#ff7043", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels(operators, fontsize=12)
    ax.set_ylabel("Value", fontsize=12)
    ax.set_title("Quantitative Comparison of Edge Detectors", fontsize=13, pad=12)
    ax.legend(fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    for bar in list(b1) + list(b2):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.2,
            f"{bar.get_height():.1f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Canny sensitivity analysis
# ─────────────────────────────────────────────────────────────────────────────
def show_canny_sensitivity(image: np.ndarray, cfg: dict, total_pixels: int):
    _mpl_dark()

    # Vary sigma
    sigma_values = [0.5, 1.0, 1.5, 2.5]
    low_r  = cfg["canny_low"]
    high_r = cfg["canny_high"]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(
        f"Canny — Effect of σ  (low={low_r:.2f}, high={high_r:.2f})",
        fontsize=13
    )
    for ax, s in zip(axes, sigma_values):
        res, _ = canny_edge(image, sigma=s, low_ratio=low_r, high_ratio=high_r)
        dens   = float(res.sum()) / total_pixels / 255 * 100
        ax.imshow(res, cmap="gray")
        ax.set_title(f"σ = {s}\ndensity {dens:.1f}%", fontsize=10)
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    # Vary threshold ratios
    configs = [
        (0.02, 0.06, "Very Sensitive"),
        (0.05, 0.15, "Default"),
        (0.10, 0.25, "Less Sensitive"),
        (0.20, 0.40, "Strictest"),
    ]
    sig = cfg["canny_sigma"]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(f"Canny — Effect of Threshold Ratios  (σ={sig:.1f})", fontsize=13)
    for ax, (lo, hi, label) in zip(axes, configs):
        res, _ = canny_edge(image, sigma=sig, low_ratio=lo, high_ratio=hi)
        dens   = float(res.sum()) / total_pixels / 255 * 100
        ax.imshow(res, cmap="gray")
        ax.set_title(f"{label}\nlow={lo}, high={hi}\ndensity {dens:.1f}%", fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    cfg = sidebar_controls()

    # Header
    st.markdown('<div class="hero-title">🔬 Edge Detection Lab</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="hero-sub">Pure mathematical edge detection — no OpenCV functions used</div>',
        unsafe_allow_html=True,
    )

    # ── Determine active image source ──────────────────────────────────────
    mode = cfg["source_mode"]
    if mode == "📁 Upload file" and cfg["uploaded"] is not None:
        file_obj = cfg["uploaded"]
        src_label = "Uploaded"
    elif mode == "📷 Live camera" and cfg["camera_img"] is not None:
        file_obj = cfg["camera_img"]
        src_label = "Camera"
    else:
        file_obj  = None
        src_label = "Camera — waiting" if mode == "📷 Live camera" else "Synthetic"

    image = load_image(file_obj)
    total_pixels = image.size

    # ── Camera waiting notice ───────────────────────────────────────────────
    if mode == "📷 Live camera" and cfg["camera_img"] is None:
        st.info(
            "📷 **Camera mode active** — take a photo using the camera widget in the sidebar "
            "to start edge detection on a live frame.",
            icon="📷",
        )

    # Show original
    col_img, col_info = st.columns([1, 2])
    with col_img:
        st.markdown('<div class="section-header">Original Image</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(4, 4))
        fig.patch.set_facecolor("#0f0f1a")
        ax.set_facecolor("#1a1a2e")
        ax.imshow(image, cmap="gray", vmin=0, vmax=1)
        ax.set_title("Grayscale Input", color="white", fontsize=12, pad=8)
        ax.axis("off")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with col_info:
        st.markdown('<div class="section-header">Image Info</div>', unsafe_allow_html=True)
        h, w = image.shape
        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Height", f"{h} px")
        with c2:
            st.metric("Width", f"{w} px")
        with c3:
            st.metric("Source", src_label)

        st.markdown(
            """
            **Operators available:**
            <br>
            <span class="operator-chip">Roberts Cross</span>
            <span class="operator-chip">Prewitt</span>
            <span class="operator-chip">Sobel</span>
            <span class="operator-chip">LoG</span>
            <span class="operator-chip">Canny</span>
            """,
            unsafe_allow_html=True,
        )
        st.info(
            "All implementations are built from scratch with NumPy stride tricks. "
            "Adjust parameters in the **sidebar** to explore the effect on edge detection.",
            icon="ℹ️",
        )

    st.markdown("---")

    # Run selected operators
    active_ops = [op for op, sel in cfg["operators"].items() if sel]
    if not active_ops:
        st.warning("Please select at least one operator in the sidebar.")
        return

    with st.spinner("Running edge detectors…"):
        results = {"image": image}

        if "Roberts Cross" in active_ops:
            results["roberts"] = roberts_edge(image)

        if "Prewitt" in active_ops:
            results["prewitt"] = prewitt_edge(image)

        if "Sobel" in active_ops:
            results["sobel"] = sobel_edge(image)

        if "LoG" in active_ops:
            results["log"] = log_edge(image, sigma=cfg["log_sigma"], kernel_size=cfg["log_ksize"])

        if "Canny" in active_ops:
            results["canny"] = canny_edge(
                image,
                sigma=cfg["canny_sigma"],
                low_ratio=cfg["canny_low"],
                high_ratio=cfg["canny_high"],
            )

    # Individual panels
    st.markdown('<div class="section-header">📈 Per-Operator Results</div>', unsafe_allow_html=True)
    for op in active_ops:
        show_operator_panel(op, results, cfg, total_pixels)

    # Comparison grid
    if len(active_ops) > 1:
        st.markdown("---")
        st.markdown('<div class="section-header">🖼️ Side-by-Side Comparison</div>', unsafe_allow_html=True)
        show_comparison(results, active_ops, cfg, total_pixels)

    # Quantitative analysis
    if cfg["show_quant"]:
        st.markdown("---")
        st.markdown('<div class="section-header">📊 Quantitative Analysis</div>', unsafe_allow_html=True)
        show_quantitative(results, active_ops, cfg, total_pixels)

    # Canny sensitivity (only when Canny is active)
    if "Canny" in active_ops:
        st.markdown("---")
        st.markdown('<div class="section-header">🔮 Canny Parameter Sensitivity</div>', unsafe_allow_html=True)
        st.caption("Fixed low-/high-ratio sweep (left) and fixed-sigma threshold sweep (right).")
        show_canny_sensitivity(image, cfg, total_pixels)

    # Summary table
    st.markdown("---")
    st.markdown('<div class="section-header">📚 Operator Summary</div>', unsafe_allow_html=True)
    st.table({
        "Operator":          ["Roberts Cross", "Prewitt", "Sobel", "LoG",               "Canny"],
        "Kernel":            ["2×2",           "3×3",     "3×3",   "Variable (Gauss+Lap)", "Multi-stage"],
        "Derivative order":  ["1st",           "1st",     "1st",   "2nd",              "1st"],
        "Noise sensitivity": ["Very High",     "Moderate","Low-Mod","Low (post-blur)",   "Very Low"],
        "Edge quality":      ["Thin diagonal", "H/V edges","Smooth, weighted","Zero-crossings","Thin, connected"],
    })

    st.caption(
        "All convolutions implemented with NumPy stride tricks — no OpenCV edge-detection "
        "functions used anywhere. — Pure Mathematical Edge Detection Lab"
    )


if __name__ == "__main__":
    main()
