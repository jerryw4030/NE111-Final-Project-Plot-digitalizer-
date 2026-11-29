"""NE111 Term Project — Plot Digitizer Web Application

A single-page Streamlit web application for extracting calibrated (x, y) data
from images of scientific and engineering graphs.

Features
--------
- Supports PNG, JPG/JPEG, GIF, TIF/TIFF, BMP, and WebP images (colour & greyscale,
  8-bit/16-bit/float, RGBA transparency, multi-page TIFF/GIF, and EXIF rotation).
- Two-phase workflow:
  1. 3-point affine axis calibration (Origin O, X-axis point X, Y-axis point Y)
     handling arbitrary scan rotation/tilt, non-orthogonal scans, linear axes,
     semi-log axes, and log-log axes.
  2. Multi-dataset point digitizing with distinct per-dataset colours, undo,
     sub-pixel nudge, optional ink-snapping, dataset renaming, and deletion.
- Bonus features:
  1. Interactive image zoom (up to 12x) with pan sliders, click-to-zoom tool,
     and clickable viewport minimap for precise point selection.
  2. Real-time editable data tables (per-dataset and combined multi-dataset CSV
     table) where editing, adding, or deleting rows automatically updates the
     markers overlaid on the graph.
- Exports standardized two-header-row CSV files matching the NE111 specification:
  Row 1 = dataset names, Row 2 = chosen x and y axis labels, Rows 3+ = x, y values.

Run locally:
    uv run streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import math
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.ndimage as spim
import streamlit as st
from PIL import Image, ImageDraw, ImageFont, ImageOps
from streamlit_image_coordinates import streamlit_image_coordinates

# --------------------------------------------------------------------------- #
# Page configuration & styling
# --------------------------------------------------------------------------- #
st.set_page_config(
    page_title="NE111 Plot Digitizer",
    page_icon="📐",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@500;600&family=Space+Grotesk:wght@500;700&display=swap');

    /* Engineering graph-paper background */
    [data-testid="stAppViewContainer"] {
        background-color: #f7f5ee;
        background-image:
            linear-gradient(to right, rgba(15, 23, 42, 0.05) 1px, transparent 1px),
            linear-gradient(to bottom, rgba(15, 23, 42, 0.05) 1px, transparent 1px);
        background-size: 24px 24px;
    }

    [data-testid="stHeader"] {
        background: transparent !important;
    }

    [data-testid="stSidebar"] {
        background-color: #ebe7dc !important;
        border-right: 3px solid #0f172a !important;
    }

    h1, h2, h3, .hero-title {
        font-family: 'Space Grotesk', system-ui, sans-serif !important;
        letter-spacing: -0.02em;
    }

    code, .step-title, .hero-badge {
        font-family: 'IBM Plex Mono', monospace !important;
    }

    .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    /* Bold Neo-Brutalist Header Block */
    .hero-bar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
        background: #0f172a;
        color: #ffffff;
        border: 2px solid #0f172a;
        box-shadow: 5px 5px 0px #f97316;
        padding: 0.75rem 1.15rem;
        margin-bottom: 1rem;
    }
    .hero-title {
        font-size: 1.55rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0;
        line-height: 1.2;
    }
    .hero-badge {
        background: #fde047;
        color: #0f172a;
        border: 2px solid #0f172a;
        padding: 0.2rem 0.6rem;
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }

    /* Sharp-cornered Colour-Blocked Stepper Cards */
    .step-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin-bottom: 1.15rem;
    }
    .step-card {
        border: 2px solid #0f172a;
        border-radius: 0px;
        padding: 0.65rem 0.9rem;
        background: #ffffff;
        box-shadow: 4px 4px 0px #0f172a;
        border-left: 7px solid #94a3b8;
    }
    .step-card.active {
        background: #fef9c3;
        border-left: 7px solid #2563eb;
        box-shadow: 4px 4px 0px #2563eb;
    }
    .step-card.done {
        background: #dcfce7;
        border-left: 7px solid #16a34a;
        box-shadow: 4px 4px 0px #0f172a;
    }
    .step-title {
        font-size: 0.74rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #334155;
        margin-bottom: 0.15rem;
    }
    .step-body {
        font-size: 0.94rem;
        font-weight: 700;
        color: #0f172a;
        line-height: 1.35;
    }
    .step-sub {
        font-size: 0.78rem;
        color: #334155;
        margin-top: 0.12rem;
    }

    /* Sharp corners & bold borders on ALL buttons */
    div.stButton > button,
    div.stDownloadButton > button,
    div[data-testid="stPopover"] > div > button,
    button[data-testid^="stBaseButton"] {
        border-radius: 0px !important;
        border: 2px solid #0f172a !important;
        font-family: 'Space Grotesk', system-ui, sans-serif !important;
        font-weight: 700 !important;
        padding: 0.36rem 0.6rem !important;
        background-color: #ffffff !important;
        color: #0f172a !important;
        box-shadow: 3px 3px 0px #0f172a !important;
        transition: transform 0.08s ease, box-shadow 0.08s ease, background-color 0.08s ease !important;
    }

    div.stButton > button:hover:not(:disabled),
    div.stDownloadButton > button:hover:not(:disabled),
    div[data-testid="stPopover"] > div > button:hover:not(:disabled),
    button[data-testid="stBaseButton-secondary"]:hover:not(:disabled) {
        background-color: #fde047 !important;
        color: #0f172a !important;
        transform: translate(-1px, -1px) !important;
        box-shadow: 4px 4px 0px #0f172a !important;
    }

    div.stButton > button:active:not(:disabled),
    div.stDownloadButton > button:active:not(:disabled),
    div[data-testid="stPopover"] > div > button:active:not(:disabled) {
        transform: translate(2px, 2px) !important;
        box-shadow: 1px 1px 0px #0f172a !important;
    }

    /* Primary action buttons (Load Sample, Download CSV) */
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background-color: #2563eb !important;
        color: #ffffff !important;
        border: 2px solid #0f172a !important;
        box-shadow: 3px 3px 0px #0f172a !important;
    }

    button[kind="primary"]:hover:not(:disabled),
    button[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
        background-color: #f97316 !important;
        color: #ffffff !important;
        transform: translate(-1px, -1px) !important;
        box-shadow: 4px 4px 0px #0f172a !important;
    }

    div.stButton > button:disabled,
    div.stDownloadButton > button:disabled,
    button[data-testid^="stBaseButton"]:disabled {
        background-color: #e2e8f0 !important;
        color: #64748b !important;
        border-color: #94a3b8 !important;
        box-shadow: none !important;
        opacity: 0.65 !important;
    }

    /* Sharp corners & crisp borders on inputs, selectboxes, colour pickers, expanders, uploaders & alerts */
    div[data-baseweb="input"],
    div[data-baseweb="select"] > div {
        border-radius: 0px !important;
        border: 2px solid #0f172a !important;
        background-color: #ffffff !important;
    }

    div[data-baseweb="base-input"],
    div[data-baseweb="input"] input,
    [data-testid="stColorPickerBlock"],
    [data-testid="stColorPicker"] > div > div {
        border-radius: 0px !important;
        background-color: #ffffff !important;
    }

    [data-testid="stColorPickerBlock"] {
        border: 2px solid #0f172a !important;
    }

    [data-testid="stFileUploaderDropzone"] {
        border-radius: 0px !important;
        border: 2px dashed #0f172a !important;
        background-color: #fefce8 !important;
    }

    [data-testid="stExpander"],
    [data-testid="stExpander"] details {
        border-radius: 0px !important;
        border: 2px solid #0f172a !important;
        background-color: #ffffff !important;
        box-shadow: 3px 3px 0px #0f172a;
    }

    [data-testid="stAlert"] {
        border-radius: 0px !important;
        border: 2px solid #0f172a !important;
        box-shadow: 3px 3px 0px #0f172a;
    }

    /* Crisp drafting frame around the interactive plot canvas & data tables */
    iframe[title="streamlit_image_coordinates.streamlit_image_coordinates"] {
        border: 2px solid #0f172a !important;
        border-radius: 0px !important;
        box-shadow: 5px 5px 0px #0f172a !important;
        background: #ffffff;
    }

    [data-testid="stDataFrame"],
    [data-testid="stDataEditor"] {
        border: 2px solid #0f172a !important;
        border-radius: 0px !important;
        box-shadow: 3px 3px 0px #0f172a;
    }

    button[data-baseweb="tab"] {
        border-radius: 0px !important;
        font-family: 'Space Grotesk', system-ui, sans-serif !important;
        font-weight: 700 !important;
    }
</style>
"""

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
CANVAS_WIDTH = 1050
MINIMAP_WIDTH = 280

# High-contrast, colourblind-distinguishable palette; every new dataset gets a new colour
PALETTE = [
    "#E6194B",  # Crimson Red
    "#0072B2",  # Strong Blue
    "#009E73",  # Bluish Green
    "#F58231",  # Vivid Orange
    "#911EB4",  # Purple
    "#008080",  # Teal
    "#F032E6",  # Magenta
    "#9A6324",  # Warm Brown
    "#000075",  # Navy
    "#808000",  # Olive
    "#D55E00",  # Vermilion
    "#469990",  # Seafoam
]

CAL_KEYS = ["O", "X", "Y"]
CAL_LABELS = {
    "O": "Origin (O)",
    "X": "X-axis point (X)",
    "Y": "Y-axis point (Y)",
}
CAL_STEPS = [CAL_LABELS[k] for k in CAL_KEYS]

MODES = [
    "1. Calibrate Axes",
    "2. Digitize Points",
    "🔍 Click to Zoom",
]
SCALES = ["Linear", "Logarithmic"]
IMAGE_TYPES = ["png", "jpg", "jpeg", "gif", "tif", "tiff", "bmp", "webp"]
SYNCED_AXIS_KEYS = ("xlabel", "ylabel", "xscale", "yscale", "x0", "y0", "x1", "y1")


# --------------------------------------------------------------------------- #
# Image loading, enhancement & demo generators
# --------------------------------------------------------------------------- #
def load_image(file) -> tuple[np.ndarray, str]:
    """Load an uploaded image file (colour or greyscale) as an RGB uint8 array.

    Handles PNG, JPG/JPEG, GIF, TIF/TIFF, BMP, WebP, multi-frame files, EXIF
    orientation, 1-bit/8-bit/16-bit/float greyscale, CMYK, and alpha channels.
    Returns (rgb_array, detected_mode_description).
    """
    img = Image.open(file)
    orig_format = img.format or "Image"
    try:
        img.seek(0)  # First frame of animated GIF or multi-page TIFF
    except EOFError:
        pass
    img.load()
    img = ImageOps.exif_transpose(img)

    raw_mode = img.mode
    is_grey = raw_mode in ("1", "L", "LA", "I", "F") or raw_mode.startswith("I;16")

    if raw_mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        arr = np.asarray(img, dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        lo = float(finite.min()) if finite.size else 0.0
        hi = float(finite.max()) if finite.size else 1.0
        scaled = (arr - lo) / (hi - lo) * 255.0 if hi > lo else np.zeros_like(arr)
        img = Image.fromarray(np.clip(scaled, 0, 255).astype(np.uint8))

    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        rgba = img.convert("RGBA")
        paper = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        paper.alpha_composite(rgba)
        img = paper

    rgb = np.asarray(img.convert("RGB"), dtype=np.uint8).copy()
    if not is_grey and rgb.ndim == 3:
        # Also detect greyscale scans saved inside 3-channel RGB containers
        if np.max(np.abs(rgb[:, :, 0].astype(int) - rgb[:, :, 1].astype(int))) <= 2 and \
           np.max(np.abs(rgb[:, :, 1].astype(int) - rgb[:, :, 2].astype(int))) <= 2:
            is_grey = True

    kind = "Greyscale" if is_grey else "Colour"
    return rgb, f"{orig_format} · {kind}"


def enhance_scan(img: np.ndarray, grey: bool, sigma: float, stretch: bool) -> np.ndarray:
    """Optional visual cleanup for faded or noisy scanned charts."""
    out = img.astype(np.float64)
    if grey:
        lum = out @ np.array([0.299, 0.587, 0.114])
        out = np.repeat(lum[:, :, np.newaxis], 3, axis=2)
    if sigma > 0:
        out = spim.gaussian_filter(out, sigma=(sigma, sigma, 0))
    if stretch:
        lo, hi = np.percentile(out, [1.0, 99.0])
        out = (out - lo) / max(float(hi - lo), 1e-9) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def compute_ink_map(img: np.ndarray) -> np.ndarray:
    """Estimate foreground ink intensity relative to the median background paper colour."""
    paper = np.median(img.reshape(-1, 3), axis=0)
    diff = np.abs(img.astype(np.float64) - paper).sum(axis=2)
    return spim.gaussian_filter(diff, sigma=1.0)


def snap_to_ink(ink: np.ndarray, x: float, y: float, radius: int) -> tuple[float, float]:
    """Pull a click toward the centre of mass of nearby dark/coloured curve ink."""
    h, w = ink.shape
    c0, c1 = int(max(x - radius, 0)), int(min(x + radius + 1, w))
    r0, r1 = int(max(y - radius, 0)), int(min(y + radius + 1, h))
    win = ink[r0:r1, c0:c1]
    if win.size == 0 or float(win.max()) < 35.0:
        return x, y
    weights = np.where(win >= 0.6 * float(win.max()), win, 0.0)
    if float(weights.sum()) <= 0:
        return x, y
    row_c, col_c = spim.center_of_mass(weights)
    return float(c0 + col_c), float(r0 + row_c)


@st.cache_data(show_spinner=False)
def make_demo_plot(preset: str) -> tuple[np.ndarray, dict]:
    """Generate realistic synthetic plots for testing all NE111 rubric cases."""
    rng = np.random.default_rng(111)

    if preset == "linear":
        t = np.linspace(0, 10, 11)
        fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=125)
        ax.plot(t, 92 * (1 - np.exp(-0.38 * t)), "o-", color="#1d4ed8", lw=2, ms=6, label="Catalyst A")
        ax.plot(t, 68 * (1 - np.exp(-0.22 * t)), "s--", color="#dc2626", lw=2, ms=6, label="Catalyst B")
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 100)
        ax.set_xlabel("Time (min)", fontsize=11)
        ax.set_ylabel("Conversion (%)", fontsize=11)
        ax.set_title("Reactor Conversion vs. Time", fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        meta = {
            "label": "Demo · Linear Multi-Curve",
            "info": "PNG · Colour",
            "xlabel": "Time (min)",
            "ylabel": "Conversion (%)",
            "xscale": "Linear",
            "yscale": "Linear",
            "x0": "0", "y0": "0", "x1": "10", "y1": "100",
        }
        return rgb, meta

    if preset == "semilog_rotated":
        t = np.linspace(0.5, 9.5, 10)
        fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=125)
        ax.semilogy(t, 800 * np.exp(-0.55 * t) * rng.normal(1, 0.04, t.size),
                    "o-", color="#0f766e", lw=1.8, ms=6, label="Sample A")
        ax.semilogy(t, 320 * np.exp(-0.24 * t) * rng.normal(1, 0.04, t.size),
                    "^--", color="#b45309", lw=1.8, ms=6, label="Sample B")
        ax.set_xlim(0, 10)
        ax.set_ylim(1, 1000)
        ax.set_xlabel("Time (s)", fontsize=11)
        ax.set_ylabel("Signal Intensity (counts)", fontsize=11)
        ax.set_title("Fluorescence Decay (Rotated Scan +2.5°)", fontsize=12)
        ax.grid(True, which="both", alpha=0.28)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        rgb = spim.rotate(rgb, 2.5, reshape=True, cval=255, order=1)
        noise = rng.normal(0, 3.5, rgb.shape)
        rgb = np.clip(rgb + noise, 0, 255).astype(np.uint8)
        meta = {
            "label": "Demo · Semi-Log Rotated Scan",
            "info": "TIFF Scan · Colour (+2.5° tilt)",
            "xlabel": "Time (s)",
            "ylabel": "Signal Intensity (counts)",
            "xscale": "Linear",
            "yscale": "Logarithmic",
            "x0": "0", "y0": "1", "x1": "10", "y1": "1000",
        }
        return rgb, meta

    if preset == "loglog":
        f = np.logspace(-1, 2, 10)
        fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=125)
        ax.loglog(f, 120 * (f ** 0.72), "o-", color="#7c3aed", lw=2, ms=6, label="G' (Storage)")
        ax.loglog(f, 45 * (f ** 0.48), "d--", color="#db2777", lw=2, ms=6, label="G'' (Loss)")
        ax.set_xlim(0.1, 100)
        ax.set_ylim(1, 10000)
        ax.set_xlabel("Frequency (Hz)", fontsize=11)
        ax.set_ylabel("Modulus (Pa)", fontsize=11)
        ax.set_title("Polymer Hydrogel Frequency Sweep (Log-Log)", fontsize=12)
        ax.grid(True, which="both", alpha=0.28)
        ax.legend(frameon=True)
        fig.tight_layout()
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        plt.close(fig)
        meta = {
            "label": "Demo · Log-Log Plot",
            "info": "PNG · Colour",
            "xlabel": "Frequency (Hz)",
            "ylabel": "Modulus (Pa)",
            "xscale": "Logarithmic",
            "yscale": "Logarithmic",
            "x0": "0.1", "y0": "1", "x1": "100", "y1": "10000",
        }
        return rgb, meta

    # Greyscale textbook scan
    strain = np.linspace(0, 0.20, 12)
    fig, ax = plt.subplots(figsize=(7.2, 4.7), dpi=125)
    ax.plot(strain, 460 * (1 - np.exp(-24 * strain)), "ko-", lw=1.8, ms=5, label="Annealed 300°C")
    ax.plot(strain, 310 * (1 - np.exp(-18 * strain)), "ks--", mfc="white", lw=1.8, ms=5, label="As-cast")
    ax.set_xlim(0, 0.20)
    ax.set_ylim(0, 500)
    ax.set_xlabel("Strain (mm/mm)", fontsize=11)
    ax.set_ylabel("Stress (MPa)", fontsize=11)
    ax.set_title("Tensile Stress-Strain Curve (Greyscale Scan)", fontsize=12)
    ax.grid(True, alpha=0.35, color="#666666")
    ax.legend(frameon=True)
    fig.tight_layout()
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())[:, :, :3]
    plt.close(fig)
    # Pass through true 8-bit greyscale ('L') conversion via load_image to verify greyscale pipeline
    buf = io.BytesIO()
    Image.fromarray(rgba).convert("L").save(buf, format="PNG")
    buf.seek(0)
    rgb, info = load_image(buf)
    meta = {
        "label": "Demo · Greyscale Textbook Scan",
        "info": info,
        "xlabel": "Strain (mm/mm)",
        "ylabel": "Stress (MPa)",
        "xscale": "Linear",
        "yscale": "Linear",
        "x0": "0", "y0": "0", "x1": "0.2", "y1": "500",
    }
    return rgb, meta


# --------------------------------------------------------------------------- #
# Calibration & Coordinate Transform Mathematics
# --------------------------------------------------------------------------- #
_SUPERSCRIPT_MAP = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺", "0123456789-+")


def parse_axis_number(raw: str) -> float:
    """Parse numeric axis values including standard floats, 1e-3, 10^-3, 2.5*10^4, 10⁻³, and 10,000."""
    s = str(raw).strip()
    if not s:
        raise ValueError("Empty axis value")
    s = s.replace("−", "-").replace("–", "-").replace(",", "")
    if any(ch in "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺" for ch in s):
        m_sup = re.fullmatch(r"([+-]?(?:\d+\.?\d*|\.\d+)?\s*(?:[x×\*]\s*)?10)([⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺]+)", s)
        if m_sup:
            s = f"{m_sup.group(1)}^{m_sup.group(2).translate(_SUPERSCRIPT_MAP)}"
        else:
            s = s.translate(_SUPERSCRIPT_MAP)
    try:
        return float(s)
    except ValueError:
        pass

    m = re.fullmatch(
        r"([+-]?(?:\d+\.?\d*|\.\d+))?\s*(?:[x×\*]\s*)?10\s*(?:\^|\*\*)\s*\(?\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*\)?",
        s,
        flags=re.IGNORECASE,
    )
    if m:
        coeff_str, exp_str = m.group(1), m.group(2)
        if coeff_str in (None, "", "+"):
            coeff = 1.0
        elif coeff_str == "-":
            coeff = -1.0
        else:
            coeff = float(coeff_str)
        return coeff * (10.0 ** float(exp_str))

    raise ValueError(f"Invalid number: {raw!r}")


def _to_axis_space(val: float, is_log: bool) -> float:
    return math.log10(val) if is_log else val


def _from_axis_space(u: float, is_log: bool) -> float:
    if is_log:
        with np.errstate(over="ignore"):
            return float(np.power(10.0, u))
    return float(u)


def build_calibration(
    cal_px: dict[str, tuple[float, float] | None],
    vals: dict[str, str],
    xlog: bool,
    ylog: bool,
) -> tuple[dict | None, str | None]:
    """Construct the 2D affine + linear/logarithmic calibration mapping.

    Uses three clicked points:
      O : origin reference with data coordinates (x0, y0)
      X : point along the x-axis (where y = y0) with x-coordinate x1
      Y : point along the y-axis (where x = x0) with y-coordinate y1

    Any pixel P satisfies P - O = s*(X - O) + t*(Y - O), solving cleanly for (s, t)
    even when the scanned image is rotated, stretched, or slightly sheared.
    """
    missing = [CAL_LABELS[k] for k in CAL_KEYS if cal_px.get(k) is None]
    if missing:
        return None, f"Click the remaining calibration point(s): {', '.join(missing)}."

    try:
        x0 = parse_axis_number(vals["x0"])
        y0 = parse_axis_number(vals["y0"])
        x1 = parse_axis_number(vals["x1"])
        y1 = parse_axis_number(vals["y1"])
    except (ValueError, TypeError):
        return None, "Calibration axis values must be valid numbers (e.g. 0, 100, 0.01, 1e-3, or 10^-3)."

    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        return None, "Calibration axis values must be finite numbers."

    if xlog and (x0 <= 0 or x1 <= 0):
        return None, "Logarithmic X-axis requires strictly positive values (> 0) at both O and X."
    if ylog and (y0 <= 0 or y1 <= 0):
        return None, "Logarithmic Y-axis requires strictly positive values (> 0) at both O and Y."

    u0, u1 = _to_axis_space(x0, xlog), _to_axis_space(x1, xlog)
    v0, v1 = _to_axis_space(y0, ylog), _to_axis_space(y1, ylog)
    if u0 == u1:
        return None, "The X value at Origin (O) and at the X-axis point (X) must be different."
    if v0 == v1:
        return None, "The Y value at Origin (O) and at the Y-axis point (Y) must be different."

    O = np.array(cal_px["O"], dtype=np.float64)
    ex = np.array(cal_px["X"], dtype=np.float64) - O
    ey = np.array(cal_px["Y"], dtype=np.float64) - O
    nx, ny = float(np.linalg.norm(ex)), float(np.linalg.norm(ey))
    det = float(ex[0] * ey[1] - ex[1] * ey[0])

    if nx < 3.0 or ny < 3.0 or abs(det) < 1e-3 * nx * ny:
        return None, "The three calibration points are collinear or too close together. Please re-click O, X, and Y."

    basis_inv = np.linalg.inv(np.array([[ex[0], ey[0]], [ex[1], ey[1]]], dtype=np.float64))

    # Image y points downward, so screen-space angle of +x axis is atan2(-ey_x, ex_x)
    tilt_deg = math.degrees(math.atan2(-ex[1], ex[0]))
    tilt_deg = ((tilt_deg + 90.0) % 180.0) - 90.0
    cos_ang = max(-1.0, min(1.0, float(np.dot(ex, ey)) / (nx * ny)))
    axes_angle_deg = math.degrees(math.acos(cos_ang))

    return {
        "O": O,
        "ex": ex,
        "ey": ey,
        "minv": basis_inv,
        "u0": u0,
        "u1": u1,
        "v0": v0,
        "v1": v1,
        "x0": x0,
        "x1": x1,
        "y0": y0,
        "y1": y1,
        "xlog": xlog,
        "ylog": ylog,
        "tilt": tilt_deg,
        "between": axes_angle_deg,
    }, None


def pixel_to_data(cal: dict, p: tuple[float, float] | list[float]) -> tuple[float, float]:
    """Convert original-image pixel (px, py) to calibrated data coordinates (x, y)."""
    s, t = cal["minv"] @ (np.asarray(p, dtype=np.float64) - cal["O"])
    u = cal["u0"] + float(s) * (cal["u1"] - cal["u0"])
    v = cal["v0"] + float(t) * (cal["v1"] - cal["v0"])
    return _from_axis_space(u, cal["xlog"]), _from_axis_space(v, cal["ylog"])


def data_to_pixel(cal: dict, x: float, y: float) -> tuple[float, float] | None:
    """Convert calibrated data coordinates (x, y) back to original-image pixel (px, py)."""
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    if (cal["xlog"] and x <= 0) or (cal["ylog"] and y <= 0):
        return None
    u = _to_axis_space(x, cal["xlog"])
    v = _to_axis_space(y, cal["ylog"])
    s = (u - cal["u0"]) / (cal["u1"] - cal["u0"])
    t = (v - cal["v0"]) / (cal["v1"] - cal["v0"])
    p = cal["O"] + s * cal["ex"] + t * cal["ey"]
    return float(p[0]), float(p[1])


# --------------------------------------------------------------------------- #
# CSV Export & Curve Statistics
# --------------------------------------------------------------------------- #
def _fmt_num(v: float) -> str:
    return f"{v:.8g}"


def get_dataset_points(ds: dict, cal: dict, sort_by_x: bool = False) -> list[tuple[float, float]]:
    """Compute calibrated (x, y) list for a dataset, optionally sorted by x."""
    pts = [pixel_to_data(cal, p) for p in ds["pix"]]
    if sort_by_x and len(pts) > 1:
        pts.sort(key=lambda xy: xy[0])
    return pts


def build_csv(
    datasets: list[dict],
    cal: dict,
    xlabel: str,
    ylabel: str,
    sort_by_x: bool = False,
    include_empty: bool = False,
) -> str:
    """Build two-header-row CSV matching the NE111 project handout specification:

    Row 1: Dataset 1, "", Dataset 2, "", ...
    Row 2: x-label, y-label, x-label, y-label, ...
    Row 3+: x, y values (blank-padded when datasets have unequal lengths).
    """
    selected = datasets if include_empty else [d for d in datasets if d["pix"]]
    if not selected:
        selected = datasets[:1]

    xl = (xlabel or "x").strip() or "x"
    yl = (ylabel or "y").strip() or "y"

    cols = [(ds["name"], get_dataset_points(ds, cal, sort_by_x=sort_by_x)) for ds in selected]
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")

    # Row 1: Dataset names
    writer.writerow([cell for name, _ in cols for cell in (name, "")])
    # Row 2: Chosen axis labels
    writer.writerow([xl, yl] * len(cols))
    # Subsequent rows: x and y values
    max_len = max((len(pts) for _, pts in cols), default=0)
    for r in range(max_len):
        row: list[str] = []
        for _, pts in cols:
            if r < len(pts):
                row.extend([_fmt_num(pts[r][0]), _fmt_num(pts[r][1])])
            else:
                row.extend(["", ""])
        writer.writerow(row)

    return out.getvalue()


def trapezoid_area(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 2:
        return float("nan")
    arr = np.asarray(sorted(pts, key=lambda item: item[0]), dtype=np.float64)
    return float(np.sum(0.5 * (arr[1:, 1] + arr[:-1, 1]) * np.diff(arr[:, 0])))


def fit_polynomial_curve(
    pts: list[tuple[float, float]],
    degree: int,
    xlog: bool,
    ylog: bool,
) -> tuple[np.ndarray, np.ndarray] | None:
    arr = np.asarray(pts, dtype=np.float64)
    if len(arr) <= degree:
        return None
    if (xlog and np.any(arr[:, 0] <= 0)) or (ylog and np.any(arr[:, 1] <= 0)):
        return None
    ux = np.log10(arr[:, 0]) if xlog else arr[:, 0]
    uy = np.log10(arr[:, 1]) if ylog else arr[:, 1]
    if float(ux.max() - ux.min()) <= 0:
        return None
    poly = np.polynomial.Polynomial.fit(ux, uy, degree)
    sx = np.linspace(float(ux.min()), float(ux.max()), 200)
    sy = poly(sx)
    return (10.0 ** sx if xlog else sx), (10.0 ** sy if ylog else sy)


# --------------------------------------------------------------------------- #
# Session persistence (.npz)
# --------------------------------------------------------------------------- #
def serialize_session(ss) -> bytes:
    counts = [len(d["pix"]) for d in ss.datasets]
    pts_list = [np.asarray(d["pix"], dtype=np.float64).reshape(-1, 2) for d in ss.datasets]
    cal_arr = np.array(
        [ss.cal_px[k] if ss.cal_px[k] is not None else [np.nan, np.nan] for k in CAL_KEYS],
        dtype=np.float64,
    )
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        img=ss.img,
        img_label=np.array(ss.img_label),
        img_info=np.array(ss.img_info),
        cal_px=cal_arr,
        cal_vals=np.array([ss.x0, ss.y0, ss.x1, ss.y1], dtype=str),
        scales=np.array([ss.xscale, ss.yscale], dtype=str),
        labels=np.array([ss.xlabel, ss.ylabel], dtype=str),
        names=np.array([d["name"] for d in ss.datasets], dtype=str),
        colors=np.array([d["color"] for d in ss.datasets], dtype=str),
        counts=np.array(counts, dtype=int),
        points=np.vstack(pts_list) if pts_list else np.zeros((0, 2), dtype=np.float64),
    )
    return buf.getvalue()


def restore_session_bytes(raw_bytes: bytes, ss) -> None:
    with np.load(io.BytesIO(raw_bytes), allow_pickle=False) as arc:
        ss.img = arc["img"].astype(np.uint8)
        ss.img_label = str(arc["img_label"])
        ss.img_info = str(arc["img_info"])
        cal_arr = arc["cal_px"]
        ss.cal_px = {
            k: (None if np.isnan(cal_arr[i]).any() else (float(cal_arr[i, 0]), float(cal_arr[i, 1])))
            for i, k in enumerate(CAL_KEYS)
        }
        x0, y0, x1, y1 = (str(v) for v in arc["cal_vals"])
        xscale, yscale = (str(v) for v in arc["scales"])
        xlabel, ylabel = (str(v) for v in arc["labels"])

        pts = arc["points"]
        stops = np.cumsum(arc["counts"])
        starts = np.hstack([0, stops[:-1]])
        ss.datasets = []
        ss.next_id = 1
        ss.color_idx = 0
        for name, color, a, b in zip(arc["names"], arc["colors"], starts, stops):
            did = ss.next_id
            ss.next_id += 1
            ss.color_idx += 1
            ss.datasets.append({
                "id": did,
                "name": str(name),
                "color": str(color),
                "pix": [(float(r[0]), float(r[1])) for r in pts[a:b]],
                "ver": 0,
                "base": None,
            })

    if not ss.datasets:
        new_dataset()
    ss.active_id = ss.datasets[0]["id"]
    ss.combined_ver = ss.get("combined_ver", 0) + 1
    all_cal = all(ss.cal_px[k] is not None for k in CAL_KEYS)
    ss.pending_updates = {
        "xlabel": xlabel,
        "ylabel": ylabel,
        "xscale": xscale if xscale in SCALES else SCALES[0],
        "yscale": yscale if yscale in SCALES else SCALES[0],
        "x0": x0,
        "y0": y0,
        "x1": x1,
        "y1": y1,
        "zoom": 1.0,
        "pan_x": 50,
        "pan_y": 50,
        "mode": MODES[1] if all_cal else MODES[0],
        "cal_step": CAL_STEPS[0],
    }


# --------------------------------------------------------------------------- #
# Session State Management & Callbacks
# --------------------------------------------------------------------------- #
def new_dataset(name: str | None = None) -> dict:
    ss = st.session_state
    did = ss.next_id
    ss.next_id += 1
    color = PALETTE[ss.color_idx % len(PALETTE)]
    ss.color_idx += 1
    ds = {
        "id": did,
        "name": name or f"Dataset {did}",
        "color": color,
        "pix": [],
        "ver": 0,
        "base": None,
    }
    ss.datasets.append(ds)
    return ds


def touch_dataset(ds: dict) -> None:
    ds["ver"] += 1
    ds["base"] = None
    st.session_state.combined_ver = st.session_state.get("combined_ver", 0) + 1


def touch_all_datasets() -> None:
    for d in st.session_state.datasets:
        d["ver"] += 1
        d["base"] = None
    st.session_state.combined_ver = st.session_state.get("combined_ver", 0) + 1


def reset_workspace_for_new_image() -> None:
    ss = st.session_state
    ss.cal_px = {k: None for k in CAL_KEYS}
    ss.datasets = []
    ss.next_id = 1
    ss.color_idx = 0
    first = new_dataset()
    ss.active_id = first["id"]
    ss.cal_sig = None
    ss.combined_ver = ss.get("combined_ver", 0) + 1
    ss.prev_nonzoom_mode = MODES[0]


def init_state() -> None:
    ss = st.session_state
    ss.setdefault("img", None)
    ss.setdefault("img_id", None)
    ss.setdefault("img_label", "")
    ss.setdefault("img_info", "")
    ss.setdefault("last_click_stamp", None)
    ss.setdefault("last_minimap_stamp", None)
    ss.setdefault("last_session_id", None)
    ss.setdefault("pending_updates", {})
    ss.setdefault("pending_session_bytes", None)
    ss.setdefault("session_error", None)
    ss.setdefault("combined_ver", 0)
    ss.setdefault("prev_nonzoom_mode", MODES[0])

    # Default widget states
    ss.setdefault("xlabel", "x")
    ss.setdefault("ylabel", "y")
    ss.setdefault("xscale", SCALES[0])
    ss.setdefault("yscale", SCALES[0])
    ss.setdefault("x0", "0")
    ss.setdefault("y0", "0")
    ss.setdefault("x1", "10")
    ss.setdefault("y1", "10")
    ss.setdefault("mode", MODES[0])
    ss.setdefault("cal_step", CAL_STEPS[0])
    ss.setdefault("zoom", 1.0)
    ss.setdefault("pan_x", 50)
    ss.setdefault("pan_y", 50)
    ss.setdefault("marker_size", 6)
    ss.setdefault("show_numbers", False)
    ss.setdefault("connect_lines", False)
    ss.setdefault("snap_ink", False)
    ss.setdefault("snap_radius", 8)
    ss.setdefault("csv_filename", "digitized_data.csv")
    for k in SYNCED_AXIS_KEYS:
        ss.setdefault(f"in_{k}", ss[k])

    if "datasets" not in ss or not ss.datasets:
        reset_workspace_for_new_image()


def get_active_dataset() -> dict:
    ss = st.session_state
    for d in ss.datasets:
        if d["id"] == ss.active_id:
            return d
    ss.active_id = ss.datasets[0]["id"]
    return ss.datasets[0]


# ---- Widget Callbacks ----------------------------------------------------- #
def cb_add_dataset() -> None:
    ds = new_dataset()
    st.session_state.active_id = ds["id"]
    st.session_state.combined_ver += 1


def cb_delete_dataset() -> None:
    ss = st.session_state
    ids = [d["id"] for d in ss.datasets]
    pos = ids.index(ss.active_id) if ss.active_id in ids else 0
    ss.datasets = [d for d in ss.datasets if d["id"] != ss.active_id]
    if not ss.datasets:
        new_dataset()
    ss.active_id = ss.datasets[min(pos, len(ss.datasets) - 1)]["id"]
    ss.combined_ver += 1


def cb_rename_dataset(did: int) -> None:
    ss = st.session_state
    raw = (ss.get(f"ds_name_{did}") or "").strip()
    for d in ss.datasets:
        if d["id"] == did:
            d["name"] = raw or f"Dataset {did}"
            break
    ss.combined_ver += 1


def cb_recolor_dataset(did: int) -> None:
    ss = st.session_state
    col = ss.get(f"ds_color_{did}")
    if col:
        for d in ss.datasets:
            if d["id"] == did:
                d["color"] = col
                break


def cb_undo() -> None:
    ss = st.session_state
    if ss.mode == MODES[0]:
        # Undo most recently placed calibration point
        for k in reversed(CAL_KEYS):
            if ss.cal_px[k] is not None:
                ss.cal_px[k] = None
                ss.cal_step = CAL_LABELS[k]
                break
    else:
        ds = get_active_dataset()
        if ds["pix"]:
            ds["pix"] = ds["pix"][:-1]
            touch_dataset(ds)


def cb_clear_dataset() -> None:
    ds = get_active_dataset()
    ds["pix"] = []
    touch_dataset(ds)


def cb_reset_calibration() -> None:
    ss = st.session_state
    ss.cal_px = {k: None for k in CAL_KEYS}
    ss.cal_step = CAL_STEPS[0]
    ss.mode = MODES[0]


def cb_reset_zoom() -> None:
    ss = st.session_state
    ss.zoom = 1.0
    ss.pan_x = 50
    ss.pan_y = 50


def cb_nudge(dx: float, dy: float) -> None:
    """Fine-adjust either the selected calibration crosshair or last dataset point."""
    ss = st.session_state
    if ss.img is None:
        return
    h, w = ss.img.shape[:2]
    if ss.mode == MODES[0]:
        key = CAL_KEYS[CAL_STEPS.index(ss.cal_step)]
        pt = ss.cal_px.get(key)
        if pt is not None:
            nx = min(max(pt[0] + dx, 0.0), float(w - 1))
            ny = min(max(pt[1] + dy, 0.0), float(h - 1))
            ss.cal_px = {**ss.cal_px, key: (nx, ny)}
    else:
        ds = get_active_dataset()
        if ds["pix"]:
            px, py = ds["pix"][-1]
            nx = min(max(px + dx, 0.0), float(w - 1))
            ny = min(max(py + dy, 0.0), float(h - 1))
            ds["pix"] = ds["pix"][:-1] + [(nx, ny)]
            touch_dataset(ds)


def cb_sync_to_inline(key: str) -> None:
    st.session_state[f"in_{key}"] = st.session_state[key]


def cb_sync_from_inline(key: str) -> None:
    st.session_state[key] = st.session_state[f"in_{key}"]


def cb_fix_log_x() -> None:
    st.session_state.x0 = "1"
    st.session_state.x1 = "100"
    st.session_state.in_x0 = "1"
    st.session_state.in_x1 = "100"


def cb_fix_log_y() -> None:
    st.session_state.y0 = "1"
    st.session_state.y1 = "1000"
    st.session_state.in_y0 = "1"
    st.session_state.in_y1 = "1000"


def load_demo_into_state(preset: str) -> None:
    ss = st.session_state
    rgb, meta = make_demo_plot(preset)
    ss.img = rgb
    ss.img_id = f"demo:{preset}"
    ss.img_label = meta["label"]
    ss.img_info = meta["info"]
    reset_workspace_for_new_image()
    ss.pending_updates = {
        "xlabel": meta["xlabel"],
        "ylabel": meta["ylabel"],
        "xscale": meta["xscale"],
        "yscale": meta["yscale"],
        "x0": meta["x0"],
        "y0": meta["y0"],
        "x1": meta["x1"],
        "y1": meta["y1"],
        "zoom": 1.0,
        "pan_x": 50,
        "pan_y": 50,
        "mode": MODES[0],
        "cal_step": CAL_STEPS[0],
    }


# --------------------------------------------------------------------------- #
# Viewport & Canvas Rendering
# --------------------------------------------------------------------------- #
def _label_font(size: int = 15):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def compute_view_box(w: int, h: int, zoom: float, pan_x_pct: int, pan_y_pct: int) -> tuple[float, float, float, float]:
    bw = w / zoom
    bh = h / zoom
    left = min(max(w * (pan_x_pct / 100.0) - bw / 2.0, 0.0), w - bw)
    top = min(max(h * (pan_y_pct / 100.0) - bh / 2.0, 0.0), h - bh)
    return left, top, bw, bh


def render_canvas(
    rgb: np.ndarray,
    box: tuple[float, float, float, float],
    cal_px: dict[str, tuple[float, float] | None],
    datasets: list[dict],
    active_id: int,
    marker_size: int,
    show_numbers: bool,
    connect_lines: bool,
    cal_tags: dict[str, str] | None = None,
) -> Image.Image:
    """Crop `box` from the image, resize cleanly to CANVAS_WIDTH, and draw crisp overlays."""
    left, top, bw, bh = box
    dh = max(1, int(round(CANVAS_WIDTH * bh / bw)))
    resample = Image.Resampling.LANCZOS if bw > CANVAS_WIDTH else Image.Resampling.BICUBIC
    view = Image.fromarray(rgb).resize(
        (CANVAS_WIDTH, dh),
        resample=resample,
        box=(left, top, left + bw, top + bh),
    )
    sx, sy = CANVAS_WIDTH / bw, dh / bh
    draw = ImageDraw.Draw(view)
    font = _label_font(15)
    num_font = _label_font(13)

    def to_disp(p: tuple[float, float]) -> tuple[float, float]:
        return (p[0] - left) * sx, (p[1] - top) * sy

    # 1. Calibration axes & reference crosshairs
    c_pts = {k: to_disp(cal_px[k]) for k in CAL_KEYS if cal_px[k] is not None}
    if "O" in c_pts:
        for axis_key in ("X", "Y"):
            if axis_key in c_pts:
                draw.line([c_pts["O"], c_pts[axis_key]], fill="#ffffff", width=5)
                draw.line([c_pts["O"], c_pts[axis_key]], fill="#111827", width=2)

    for k, (cx, cy) in c_pts.items():
        r = marker_size + 6
        draw.line([(cx - r, cy), (cx + r, cy)], fill="#ffffff", width=5)
        draw.line([(cx, cy - r), (cx, cy + r)], fill="#ffffff", width=5)
        draw.line([(cx - r, cy), (cx + r, cy)], fill="#111827", width=2)
        draw.line([(cx, cy - r), (cx, cy + r)], fill="#111827", width=2)
        draw.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill="#ffffff", outline="#111827", width=2)
        tag = cal_tags.get(k, k) if cal_tags else k
        bbox = draw.textbbox((0, 0), tag, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        tx = cx - tw - 9 if cx + tw + 14 > CANVAS_WIDTH else cx + 9
        ty = cy + 8 if cy - r - th - 6 < 4 else cy - r - th - 4
        draw.text(
            (tx, ty),
            tag,
            fill="#111827",
            font=font,
            stroke_width=3,
            stroke_fill="#ffffff",
        )

    # 2. Digitized dataset points (inactive datasets first, active dataset on top)
    ordered = sorted(datasets, key=lambda d: d["id"] == active_id)
    for ds in ordered:
        is_active = ds["id"] == active_id
        r = marker_size + (1 if is_active else 0)
        disp_pts = [to_disp(p) for p in ds["pix"]]

        if connect_lines and len(disp_pts) >= 2:
            draw.line(disp_pts, fill="#ffffff", width=4)
            draw.line(disp_pts, fill=ds["color"], width=2)

        for idx, (px, py) in enumerate(disp_pts):
            if -r - 4 <= px <= CANVAS_WIDTH + r + 4 and -r - 4 <= py <= dh + r + 4:
                draw.ellipse(
                    [px - r - 2, py - r - 2, px + r + 2, py + r + 2],
                    fill="#ffffff",
                )
                draw.ellipse(
                    [px - r, py - r, px + r, py + r],
                    fill=ds["color"],
                    outline="#111827" if is_active else None,
                    width=1 if is_active else 0,
                )
                if show_numbers:
                    draw.text(
                        (px + r + 3, py - r - 5),
                        str(idx + 1),
                        fill=ds["color"],
                        font=num_font,
                        stroke_width=3,
                        stroke_fill="#ffffff",
                    )

    return view


def render_minimap(
    rgb: np.ndarray,
    box: tuple[float, float, float, float],
    cal_px: dict[str, tuple[float, float] | None],
    datasets: list[dict],
) -> Image.Image:
    """Render full-image thumbnail showing current zoomed viewport box."""
    h, w = rgb.shape[:2]
    mh = max(1, int(round(MINIMAP_WIDTH * h / w)))
    mini = Image.fromarray(rgb).resize((MINIMAP_WIDTH, mh), Image.Resampling.BILINEAR)
    sx, sy = MINIMAP_WIDTH / w, mh / h
    draw = ImageDraw.Draw(mini)

    for ds in datasets:
        for px, py in ds["pix"]:
            mx, my = px * sx, py * sy
            draw.ellipse([mx - 2, my - 2, mx + 2, my + 2], fill=ds["color"])

    for k in CAL_KEYS:
        if cal_px[k] is not None:
            mx, my = cal_px[k][0] * sx, cal_px[k][1] * sy
            draw.ellipse([mx - 2.5, my - 2.5, mx + 2.5, my + 2.5], fill="#111827")

    left, top, bw, bh = box
    x0, y0 = left * sx, top * sy
    x1, y1 = (left + bw) * sx, (top + bh) * sy
    draw.rectangle([x0 - 1, y0 - 1, x1 + 1, y1 + 1], outline="#ffffff", width=3)
    draw.rectangle([x0, y0, x1, y1], outline="#dc2626", width=2)
    return mini


# --------------------------------------------------------------------------- #
# Bidirectional Live Editable Tables
# --------------------------------------------------------------------------- #
def render_single_dataset_editor(
    ds: dict,
    cal: dict,
    xlabel: str,
    ylabel: str,
    key_prefix: str = "side_editor",
) -> bool:
    """Editable x-y table for one dataset. Updates graph markers automatically on edit."""
    if ds["base"] is None:
        coords = [pixel_to_data(cal, p) for p in ds["pix"]]
        ds["base"] = {
            "df": pd.DataFrame(coords, columns=["x", "y"], dtype=float),
            "pix": list(ds["pix"]),
        }

    base_df: pd.DataFrame = ds["base"]["df"]
    base_pix: list[tuple[float, float]] = ds["base"]["pix"]

    xl = (xlabel or "x").strip() or "x"
    yl = (ylabel or "y").strip() or "y"

    st.caption(f"**x:** `{xl}` · **y:** `{yl}`")
    edited = st.data_editor(
        base_df,
        key=f"{key_prefix}_{ds['id']}_{ds['ver']}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        height=290,
        column_config={
            "x": st.column_config.NumberColumn("x", width="small", help=xl, format="%.6g", required=False),
            "y": st.column_config.NumberColumn("y", width="small", help=yl, format="%.6g", required=False),
        },
    )

    new_pix: list[tuple[float, float]] = []
    invalid_log_rows = 0
    has_incomplete_row = False

    for pos, (_, row) in enumerate(edited.iterrows()):
        xv, yv = row["x"], row["y"]
        x_na, y_na = pd.isna(xv), pd.isna(yv)
        if x_na and y_na:
            # Newly added blank row waiting for input
            has_incomplete_row = True
            continue
        if x_na or y_na:
            has_incomplete_row = True
            continue

        xf, yf = float(xv), float(yv)
        if pos < len(base_df) and \
           math.isclose(xf, float(base_df.iloc[pos]["x"]), rel_tol=1e-7, abs_tol=1e-12) and \
           math.isclose(yf, float(base_df.iloc[pos]["y"]), rel_tol=1e-7, abs_tol=1e-12):
            new_pix.append(base_pix[pos])
            continue

        p = data_to_pixel(cal, xf, yf)
        if p is None:
            invalid_log_rows += 1
        else:
            new_pix.append(p)

    if has_incomplete_row:
        st.caption("ℹ️ Enter both **x** and **y** values to place the new point on the graph.")
        return False

    if invalid_log_rows:
        st.warning(f"{invalid_log_rows} row(s) skipped: logarithmic axes require values > 0.")

    if new_pix != ds["pix"]:
        ds["pix"] = new_pix
        touch_dataset(ds)
        return True
    return False


def render_combined_csv_editor(
    datasets: list[dict],
    cal: dict,
    xlabel: str,
    ylabel: str,
) -> bool:
    """Real-time multi-dataset CSV table editor.

    Shows all datasets side-by-side in the same column order as the exported CSV.
    Editing, adding, or clearing cells updates the corresponding dataset's graph
    markers automatically!
    """
    ss = st.session_state
    xl = (xlabel or "x").strip() or "x"
    yl = (ylabel or "y").strip() or "y"

    max_rows = max((len(d["pix"]) for d in datasets), default=0)
    col_data: dict[str, list[float]] = {}
    col_cfg: dict[str, object] = {}
    base_coords: dict[int, list[tuple[float, float]]] = {}

    for d in datasets:
        pts = [pixel_to_data(cal, p) for p in d["pix"]]
        base_coords[d["id"]] = pts
        xk = f"x_{d['id']}"
        yk = f"y_{d['id']}"
        col_data[xk] = [pts[i][0] if i < len(pts) else np.nan for i in range(max_rows)]
        col_data[yk] = [pts[i][1] if i < len(pts) else np.nan for i in range(max_rows)]
        col_cfg[xk] = st.column_config.NumberColumn(f"{d['name']} · {xl}", format="%.6g")
        col_cfg[yk] = st.column_config.NumberColumn(f"{d['name']} · {yl}", format="%.6g")

    combined_df = pd.DataFrame(col_data, dtype=float)
    edited = st.data_editor(
        combined_df,
        key=f"combined_csv_editor_{ss.combined_ver}",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config=col_cfg,
    )

    # Wait if user is halfway through typing an x/y pair in any column pair
    for d in datasets:
        xk, yk = f"x_{d['id']}", f"y_{d['id']}"
        for _, row in edited.iterrows():
            x_na, y_na = pd.isna(row[xk]), pd.isna(row[yk])
            if x_na != y_na:
                st.caption(f"ℹ️ Complete both {xl} and {yl} in **{d['name']}** to update the graph.")
                return False

    any_changed = False
    bad_count = 0
    for d in datasets:
        xk, yk = f"x_{d['id']}", f"y_{d['id']}"
        orig_pts = base_coords[d["id"]]
        orig_pix = d["pix"]
        updated_pix: list[tuple[float, float]] = []

        for pos, (_, row) in enumerate(edited.iterrows()):
            xv, yv = row[xk], row[yk]
            if pd.isna(xv) or pd.isna(yv):
                continue
            xf, yf = float(xv), float(yv)
            if pos < len(orig_pts) and \
               math.isclose(xf, orig_pts[pos][0], rel_tol=1e-7, abs_tol=1e-12) and \
               math.isclose(yf, orig_pts[pos][1], rel_tol=1e-7, abs_tol=1e-12):
                updated_pix.append(orig_pix[pos])
            else:
                p = data_to_pixel(cal, xf, yf)
                if p is None:
                    bad_count += 1
                else:
                    updated_pix.append(p)

        if updated_pix != orig_pix:
            d["pix"] = updated_pix
            touch_dataset(d)
            any_changed = True

    if bad_count:
        st.warning(f"{bad_count} edited value(s) ignored because logarithmic axes require numbers > 0.")

    return any_changed


# --------------------------------------------------------------------------- #
# Verification Plot
# --------------------------------------------------------------------------- #
def render_verification_section(cal: dict, datasets: list[dict], xlabel: str, ylabel: str) -> None:
    non_empty = [d for d in datasets if d["pix"]]
    if not non_empty:
        st.info("Click data points on the graph to see the live re-plotted verification chart and curve statistics.")
        return

    left_col, right_col = st.columns([3, 2], gap="large")
    with right_col:
        degree = st.slider(
            "Polynomial trendline degree (0 = off)",
            min_value=0,
            max_value=5,
            value=0,
            help="Fits a polynomial in axis space (log-space when logarithmic axes are active).",
        )

    fig, ax = plt.subplots(figsize=(6.4, 3.9), dpi=120)
    stats_rows = []
    xl = (xlabel or "x").strip() or "x"
    yl = (ylabel or "y").strip() or "y"

    for d in non_empty:
        pts = get_dataset_points(d, cal, sort_by_x=False)
        arr = np.asarray(pts, dtype=np.float64)
        xs, ys = arr[:, 0], arr[:, 1]
        ax.plot(xs, ys, "o-", color=d["color"], lw=1.4, ms=5.5, alpha=0.9, label=d["name"])
        if degree > 0:
            trend = fit_polynomial_curve(pts, degree, cal["xlog"], cal["ylog"])
            if trend is not None:
                ax.plot(trend[0], trend[1], "--", color=d["color"], lw=1.8, alpha=0.65)
        stats_rows.append({
            "Dataset": d["name"],
            "Points": len(pts),
            f"{xl} min": float(xs.min()),
            f"{xl} max": float(xs.max()),
            f"{yl} min": float(ys.min()),
            f"{yl} max": float(ys.max()),
            "Trapz Area": trapezoid_area(pts),
        })

    if cal["xlog"]:
        ax.set_xscale("log")
    if cal["ylog"]:
        ax.set_yscale("log")
    ax.set_xlabel(xl)
    ax.set_ylabel(yl)
    ax.set_title("Re-plotted Digitized Data")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(frameon=True)
    fig.tight_layout()

    with left_col:
        st.pyplot(fig, width="stretch")
    plt.close(fig)

    with right_col:
        st.dataframe(pd.DataFrame(stats_rows), hide_index=True, width="stretch")
        st.caption("If this clean plot matches your uploaded figure, your calibration and digitized points are accurate.")


# --------------------------------------------------------------------------- #
# UI Sections: Header Stepper & Landing Screen
# --------------------------------------------------------------------------- #
def render_workflow_stepper(cal: dict | None) -> None:
    ss = st.session_state
    has_img = ss.img is not None
    cal_done_count = sum(1 for k in CAL_KEYS if ss.cal_px[k] is not None)
    total_pts = sum(len(d["pix"]) for d in ss.datasets)
    non_empty_ds = sum(1 for d in ss.datasets if d["pix"])

    c1_state = "done" if has_img else "active"
    c2_state = "done" if (has_img and cal is not None) else ("active" if has_img else "")
    c3_state = "done" if (cal is not None and total_pts > 0) else ("active" if cal is not None else "")

    img_text = f"✓ {ss.img_label}" if has_img else "Upload or choose a sample plot"
    img_sub = f"{ss.img.shape[1]}×{ss.img.shape[0]} px · {ss.img_info}" if has_img else "PNG, JPG, GIF, TIFF · Colour or Greyscale"

    if not has_img:
        cal_text = "Waiting for image"
        cal_sub = "Linear, Semi-Log & Log-Log supported"
    elif cal is not None:
        cal_text = f"✓ Calibrated ({ss.xscale[:3]}/{ss.yscale[:3]})"
        cal_sub = f"Tilt {cal['tilt']:+.2f}° · Axes angle {cal['between']:.1f}°"
    else:
        cal_text = f"In progress ({cal_done_count}/3 points set)"
        cal_sub = "Click O, X, and Y on the graph"

    if total_pts > 0 and cal is not None:
        dig_text = f"✓ {total_pts} pt(s) across {non_empty_ds} dataset(s)"
        dig_sub = "Live CSV table & download ready below"
    elif cal is not None:
        ds = get_active_dataset()
        dig_text = f"Active: {ds['name']}"
        dig_sub = "Click along curves to extract (x, y) data"
    else:
        dig_text = f"{len(ss.datasets)} dataset(s) configured"
        dig_sub = "Complete Step 2 to unlock coordinate values"

    st.markdown(
        f"""
        <div class="step-grid">
            <div class="step-card {c1_state}">
                <div class="step-title">Step 1 · Graph Image</div>
                <div class="step-body">{img_text}</div>
                <div class="step-sub">{img_sub}</div>
            </div>
            <div class="step-card {c2_state}">
                <div class="step-title">Step 2 · Axis Calibration</div>
                <div class="step-body">{cal_text}</div>
                <div class="step-sub">{cal_sub}</div>
            </div>
            <div class="step-card {c3_state}">
                <div class="step-title">Step 3 · Digitize & Export CSV</div>
                <div class="step-body">{dig_text}</div>
                <div class="step-sub">{dig_sub}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def handle_uploaded_file(uploaded_file, error_container) -> None:
    ss = st.session_state
    fid = f"{uploaded_file.name}:{uploaded_file.size}:{getattr(uploaded_file, 'file_id', '')}"
    if ss.img_id != fid:
        try:
            rgb, info = load_image(uploaded_file)
        except Exception as exc:
            error_container.error(f"Could not read image '{uploaded_file.name}': {exc}")
            return
        ss.img = rgb
        ss.img_id = fid
        ss.img_label = uploaded_file.name
        ss.img_info = info
        reset_workspace_for_new_image()
        ss.pending_updates = {
            "zoom": 1.0,
            "pan_x": 50,
            "pan_y": 50,
            "mode": MODES[0],
            "cal_step": CAL_STEPS[0],
        }
        st.rerun()


# --------------------------------------------------------------------------- #
# Main Application Entrypoint
# --------------------------------------------------------------------------- #
def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    init_state()
    ss = st.session_state

    # Apply queued session restore or widget updates BEFORE instantiating widgets
    if ss.pending_session_bytes is not None:
        raw = ss.pending_session_bytes
        ss.pending_session_bytes = None
        try:
            restore_session_bytes(raw, ss)
            ss.session_error = None
        except Exception as exc:
            ss.session_error = f"Could not load session file: {exc}"

    if ss.pending_updates:
        for k, v in ss.pending_updates.items():
            ss[k] = v
            if k in SYNCED_AXIS_KEYS:
                ss[f"in_{k}"] = v
        ss.pending_updates = {}

    # Track last non-zoom mode so Click-to-Zoom returns seamlessly
    if ss.mode in (MODES[0], MODES[1]):
        ss.prev_nonzoom_mode = ss.mode

    # ---- Sidebar ---------------------------------------------------------- #
    sb = st.sidebar
    sb.title("📐 Plot Digitizer")
    sb.caption("NE111 Term Project · Calibrate, digitize & export graph data")

    sb.subheader("1 · Graph Image")
    sb_upload = sb.file_uploader(
        "Upload plot image",
        type=IMAGE_TYPES,
        help="Supports PNG, JPG/JPEG, GIF, TIF/TIFF, BMP, WebP (both colour and greyscale).",
        key="sidebar_uploader",
    )
    if sb_upload is not None:
        handle_uploaded_file(sb_upload, sb)

    with sb.expander("Load a sample graph", expanded=ss.img is None):
        d1, d2 = st.columns(2)
        d1.button("Linear", on_click=load_demo_into_state, args=("linear",), width="stretch", key="sb_demo_lin")
        d2.button("Semi-Log", on_click=load_demo_into_state, args=("semilog_rotated",), width="stretch", key="sb_demo_semi")
        d3, d4 = st.columns(2)
        d3.button("Log-Log", on_click=load_demo_into_state, args=("loglog",), width="stretch", key="sb_demo_log")
        d4.button("Greyscale", on_click=load_demo_into_state, args=("greyscale",), width="stretch", key="sb_demo_grey")

    sb.subheader("2 · Axes & Calibration Values")
    ac1, ac2 = sb.columns(2)
    xlabel = ac1.text_input("X-axis label", key="xlabel", on_change=cb_sync_to_inline, args=("xlabel",), placeholder="e.g. Time (s)")
    ylabel = ac2.text_input("Y-axis label", key="ylabel", on_change=cb_sync_to_inline, args=("ylabel",), placeholder="e.g. Voltage (V)")

    sc1, sc2 = sb.columns(2)
    xlog = sc1.selectbox("X scale", SCALES, key="xscale", on_change=cb_sync_to_inline, args=("xscale",)) == SCALES[1]
    ylog = sc2.selectbox("Y scale", SCALES, key="yscale", on_change=cb_sync_to_inline, args=("yscale",)) == SCALES[1]

    sb.caption("True axis values at the 3 calibration points (supports `1e-3` or `10^-3`):")
    vc1, vc2 = sb.columns(2)
    vc1.text_input("x at Origin (O)", key="x0", on_change=cb_sync_to_inline, args=("x0",))
    vc2.text_input("y at Origin (O)", key="y0", on_change=cb_sync_to_inline, args=("y0",))
    vc1.text_input("x at X-axis pt (X)", key="x1", on_change=cb_sync_to_inline, args=("x1",))
    vc2.text_input("y at Y-axis pt (Y)", key="y1", on_change=cb_sync_to_inline, args=("y1",))

    # Helpful inline guard when switching to Logarithmic while origin value is <= 0
    try:
        bad_xlog = xlog and (parse_axis_number(ss.x0) <= 0 or parse_axis_number(ss.x1) <= 0)
    except ValueError:
        bad_xlog = False
    try:
        bad_ylog = ylog and (parse_axis_number(ss.y0) <= 0 or parse_axis_number(ss.y1) <= 0)
    except ValueError:
        bad_ylog = False

    if bad_xlog:
        sb.warning("Log X requires x > 0 at O and X.")
        sb.button("Set X values to 1 → 100", on_click=cb_fix_log_x, width="stretch")
    if bad_ylog:
        sb.warning("Log Y requires y > 0 at O and Y.")
        sb.button("Set Y values to 1 → 1000", on_click=cb_fix_log_y, width="stretch")

    for k in CAL_KEYS:
        p = ss.cal_px[k]
        status = f"({p[0]:.1f}, {p[1]:.1f}) px" if p is not None else "not clicked yet"
        sb.caption(f"**{k}** · {CAL_LABELS[k]}: `{status}`")

    sb.subheader("3 · Display & Precision")
    marker_size = sb.slider("Marker size (px)", 3, 12, key="marker_size")
    mc1, mc2 = sb.columns(2)
    show_numbers = mc1.checkbox("Number pts", key="show_numbers")
    connect_lines = mc2.checkbox("Connect pts", key="connect_lines")

    snap_ink = sb.checkbox(
        "Snap clicks to curve/marker ink",
        key="snap_ink",
        help="Automatically centres clicks onto the nearest dark/coloured curve or marker within the snap radius.",
    )
    snap_radius = sb.slider("Snap radius (px)", 3, 25, key="snap_radius", disabled=not snap_ink)

    with sb.expander("Scan cleanup (optional)"):
        opt_grey = st.checkbox("Preview in greyscale", value=False)
        opt_stretch = st.checkbox("Boost scan contrast", value=False)
        opt_sigma = st.slider("Gaussian denoise (σ)", 0.0, 3.0, 0.0, 0.5)

    with sb.expander("Resume saved session (.npz)"):
        sess_up = st.file_uploader("Load .npz session", type=["npz"], key="session_uploader")
        if sess_up is not None:
            sid = f"{sess_up.name}:{sess_up.size}:{getattr(sess_up, 'file_id', '')}"
            if sid != ss.last_session_id:
                ss.last_session_id = sid
                ss.pending_session_bytes = sess_up.getvalue()
                st.rerun()
        if ss.session_error:
            st.error(ss.session_error)

    # ---- Evaluate Calibration --------------------------------------------- #
    cal, cal_err = build_calibration(
        ss.cal_px,
        {"x0": ss.x0, "y0": ss.y0, "x1": ss.x1, "y1": ss.y1},
        xlog,
        ylog,
    )

    # Rebuild cached table snapshots whenever calibration parameters change
    cal_sig = (
        tuple(ss.cal_px[k] for k in CAL_KEYS),
        (ss.x0, ss.y0, ss.x1, ss.y1),
        xlog,
        ylog,
    )
    if cal_sig != ss.get("cal_sig"):
        ss.cal_sig = cal_sig
        touch_all_datasets()

    # ---- Top Title & Stepper ---------------------------------------------- #
    st.markdown(
        """
        <div class="hero-bar">
            <div class="hero-title">📐 PLOT DIGITIZER</div>
            <div class="hero-badge">NE111 · Precision Graph Lab</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    render_workflow_stepper(cal)

    # ---- Landing View (Before Image Upload) ------------------------------- #
    if ss.img is None:
        up_col, demo_col = st.columns([3, 2], gap="large")
        with up_col:
            st.subheader("Upload a Graph Image to Begin")
            main_up = st.file_uploader(
                "Drop a PNG, JPG, GIF, or TIFF scan here (colour or greyscale)",
                type=IMAGE_TYPES,
                key="landing_uploader",
            )
            if main_up is not None:
                handle_uploaded_file(main_up, st)

            st.markdown(
                """
                **How it works in 3 quick steps:**
                1. **Calibrate the axes** — Click the **Origin (O)**, a known **X-axis point (X)**, and a known **Y-axis point (Y)** on the image, then enter their axis values in the sidebar. Supports **linear**, **semi-log**, and **log-log** plots, and automatically corrects **rotated scans**.
                2. **Digitize multiple datasets** — Click data points along each curve. Each dataset receives its own colour, and you can **zoom up to 12×**, **undo**, **nudge by 1 px**, or **edit coordinates directly in the live table**.
                3. **Download CSV** — Export a clean CSV formatted with dataset names on row 1, axis labels on row 2, and calibrated $(x, y)$ values below.
                """
            )
        with demo_col:
            st.subheader("Or Try a Sample Plot Instantly")
            st.caption("Test linear, semi-log rotated scans, log-log axes, or greyscale textbook figures:")
            st.button("📈 Load Linear Plot (2 Curves)", on_click=load_demo_into_state, args=("linear",), width="stretch", type="primary")
            st.button("🔄 Load Semi-Log Rotated Scan (+2.5° tilt)", on_click=load_demo_into_state, args=("semilog_rotated",), width="stretch")
            st.button("📊 Load Log-Log Power-Law Plot", on_click=load_demo_into_state, args=("loglog",), width="stretch")
            st.button("📰 Load Greyscale Stress-Strain Scan", on_click=load_demo_into_state, args=("greyscale",), width="stretch")
        return

    # ---- Active Workspace (Image Loaded) ---------------------------------- #
    img = ss.img
    img_h, img_w = img.shape[:2]
    ds = get_active_dataset()

    canvas_col, panel_col = st.columns([2.75, 1.85], gap="medium")

    with canvas_col:
        # Mode selector + calibration target step
        m_col1, m_col2 = st.columns([3, 2])
        mode = m_col1.radio("Interaction Mode", MODES, horizontal=True, key="mode", label_visibility="collapsed")
        if mode == MODES[0]:
            m_col2.selectbox("Calibration point to click", CAL_STEPS, key="cal_step", label_visibility="collapsed")

        # Contextual guidance banner
        if mode == MODES[0]:
            if cal is not None:
                st.success(
                    f"**Axes Calibrated!** Tilt `{cal['tilt']:+.2f}°` (auto-corrected), "
                    f"axes angle `{cal['between']:.1f}°`. Switch to **2. Digitize Points**, or click the image to refine **{ss.cal_step}**."
                )
            elif all(ss.cal_px[k] is not None for k in CAL_KEYS) and cal_err:
                st.error(cal_err)
            else:
                st.info(
                    f"**Calibrate Mode:** Click **{ss.cal_step}** on the graph below, "
                    "and set your axis labels, scales, and reference values right below."
                )
        elif mode == MODES[1]:
            if cal is None:
                st.warning(f"{cal_err} Complete calibration first, or clicks will be stored as pixels and converted once calibrated.")
            else:
                x_tag = "log" if xlog else "linear"
                y_tag = "log" if ylog else "linear"
                last_txt = ""
                if ds["pix"]:
                    lx, ly = pixel_to_data(cal, ds["pix"][-1])
                    last_txt = f" · Last: `({lx:.5g}, {ly:.5g})`"
                st.info(
                    f"**Digitizing into `{ds['name']}`** ({len(ds['pix'])} pts){last_txt} · "
                    f"X: `{ss.x0}` → `{ss.x1}` ({x_tag}), Y: `{ss.y0}` → `{ss.y1}` ({y_tag}) · "
                    f"Tilt `{cal['tilt']:+.2f}°`"
                )
        else:
            st.info("**Click to Zoom:** Click any spot on the graph to zoom in centred on that location, then continue calibrating or digitizing.")

        # Inline Axis & Calibration Controls (auto-expanded during calibration, neat 1-line bar while digitizing)
        with st.expander(
            "⚙️ Axis Labels, Scales & Calibration Values",
            expanded=(mode == MODES[0] or cal is None),
        ):
            ic1, ic2, ic3, ic4 = st.columns(4)
            ic1.text_input("X-axis label", key="in_xlabel", on_change=cb_sync_from_inline, args=("xlabel",))
            ic2.text_input("Y-axis label", key="in_ylabel", on_change=cb_sync_from_inline, args=("ylabel",))
            ic3.selectbox("X scale", SCALES, key="in_xscale", on_change=cb_sync_from_inline, args=("xscale",))
            ic4.selectbox("Y scale", SCALES, key="in_yscale", on_change=cb_sync_from_inline, args=("yscale",))

            iv1, iv2, iv3, iv4 = st.columns(4)
            iv1.text_input("x at Origin (O)", key="in_x0", on_change=cb_sync_from_inline, args=("x0",), help="e.g. 0, 0.01, 1e-3, or 10^-3")
            iv2.text_input("y at Origin (O)", key="in_y0", on_change=cb_sync_from_inline, args=("y0",), help="e.g. 0, 1, 1e-3, or 10^-3")
            iv3.text_input("x at X-axis pt (X)", key="in_x1", on_change=cb_sync_from_inline, args=("x1",), help="e.g. 10, 100, or 10^4")
            iv4.text_input("y at Y-axis pt (Y)", key="in_y1", on_change=cb_sync_from_inline, args=("y1",), help="e.g. 10, 1000, or 10^4")
            if bad_xlog or bad_ylog:
                fb1, fb2 = st.columns(2)
                if bad_xlog:
                    fb1.button("Set Log X defaults (1 → 100)", on_click=cb_fix_log_x, width="stretch", key="in_fix_x")
                if bad_ylog:
                    fb2.button("Set Log Y defaults (1 → 1000)", on_click=cb_fix_log_y, width="stretch", key="in_fix_y")

        # Quick Action Toolbar (full-width labels without truncation)
        tb = st.columns([1.0, 1.0, 1.35, 1.1])
        tb[0].button("↩ Undo", on_click=cb_undo, width="stretch", help="Undo last point (or last calibration click in Calibrate mode)")
        tb[1].button("🧹 Clear", on_click=cb_clear_dataset, width="stretch", help="Remove all points in the active dataset")
        tb[2].button("🔄 Recalibrate", on_click=cb_reset_calibration, width="stretch", help="Clear O, X, Y calibration points and recalibrate")
        nudge_step = 0.25 if ss.zoom >= 4.0 else 1.0
        with tb[3].popover("🎯 Nudge", width="stretch"):
            st.caption(f"Fine-move {'selected calibration point' if mode == MODES[0] else 'last digitized point'} ({nudge_step:g} px):")
            nc1, nc2, nc3, nc4 = st.columns(4)
            nc1.button("←", on_click=cb_nudge, args=(-nudge_step, 0.0), width="stretch")
            nc2.button("→", on_click=cb_nudge, args=(nudge_step, 0.0), width="stretch")
            nc3.button("↑", on_click=cb_nudge, args=(0.0, -nudge_step), width="stretch")
            nc4.button("↓", on_click=cb_nudge, args=(0.0, nudge_step), width="stretch")

        # Zoom & Pan Controls
        zc1, zc2, zc3, zc4 = st.columns([1.35, 1.4, 1.4, 0.85])
        zoom = zc1.slider("🔍 Zoom (×)", 1.0, 12.0, step=0.5, key="zoom")
        pan_x = zc2.slider("Pan Left ↔ Right (%)", 0, 100, key="pan_x", disabled=zoom <= 1.0)
        pan_y = zc3.slider("Pan Top ↕ Bottom (%)", 0, 100, key="pan_y", disabled=zoom <= 1.0)
        zc4.write("")
        zc4.button("1× Fit", on_click=cb_reset_zoom, width="stretch", disabled=zoom <= 1.0, help="Reset zoom to full image")

        # Render zoomed canvas & capture clicks
        shown_img = enhance_scan(img, opt_grey, opt_sigma, opt_stretch) if (opt_grey or opt_sigma > 0 or opt_stretch) else img
        box = compute_view_box(img_w, img_h, zoom, pan_x, pan_y)
        cal_tags = {
            "O": f"O ({ss.x0.strip()}, {ss.y0.strip()})",
            "X": f"X ({ss.x1.strip()})",
            "Y": f"Y ({ss.y1.strip()})",
        }
        canvas_img = render_canvas(
            shown_img,
            box,
            ss.cal_px,
            ss.datasets,
            ds["id"],
            marker_size,
            show_numbers,
            connect_lines,
            cal_tags=cal_tags,
        )

        cursor_style = "zoom-in" if mode == MODES[2] else "crosshair"
        click = streamlit_image_coordinates(
            canvas_img,
            key="main_plot_canvas",
            width="stretch",
            use_column_width="always",
            cursor=cursor_style,
            image_format="PNG",
            png_compression_level=1,
        )

        if click is not None:
            stamp = (click["x"], click["y"], click.get("unix_time"))
            if stamp != ss.last_click_stamp and click.get("width") and click.get("height"):
                ss.last_click_stamp = stamp
                left, top, bw, bh = box
                ox = left + click["x"] * bw / click["width"]
                oy = top + click["y"] * bh / click["height"]
                ox = min(max(ox, 0.0), float(img_w - 1))
                oy = min(max(oy, 0.0), float(img_h - 1))

                if mode == MODES[2]:
                    # Click-to-Zoom centres right on the clicked point and returns to work mode
                    new_zoom = min(12.0, max(3.0, zoom * 2.0 if zoom > 1.0 else 3.5))
                    ss.pending_updates = {
                        "zoom": new_zoom,
                        "pan_x": int(round(100.0 * ox / img_w)),
                        "pan_y": int(round(100.0 * oy / img_h)),
                        "mode": ss.prev_nonzoom_mode,
                    }
                    st.rerun()

                if snap_ink:
                    ox, oy = snap_to_ink(compute_ink_map(img), ox, oy, snap_radius)

                if mode == MODES[0]:
                    was_all_set = all(ss.cal_px[k] is not None for k in CAL_KEYS)
                    step_idx = CAL_STEPS.index(ss.cal_step)
                    ss.cal_px = {**ss.cal_px, CAL_KEYS[step_idx]: (ox, oy)}
                    if not was_all_set:
                        remaining = [i for i, k in enumerate(CAL_KEYS) if ss.cal_px[k] is None]
                        if remaining:
                            ss.pending_updates = {"cal_step": CAL_STEPS[remaining[0]]}
                        else:
                            ss.pending_updates = {"mode": MODES[1]}
                    st.rerun()
                else:
                    ds["pix"] = ds["pix"] + [(ox, oy)]
                    touch_dataset(ds)
                    st.rerun()

    # ---- Right Panel: Minimap, Datasets & Active Live Table --------------- #
    with panel_col:
        if zoom > 1.0:
            st.markdown("##### 🗺️ Zoom Overview (Click to Pan)")
            mini_img = render_minimap(shown_img, box, ss.cal_px, ss.datasets)
            mini_click = streamlit_image_coordinates(
                mini_img,
                key="minimap_canvas",
                width=MINIMAP_WIDTH,
                cursor="pointer",
                image_format="PNG",
                png_compression_level=1,
            )
            if mini_click is not None:
                m_stamp = (mini_click["x"], mini_click["y"], mini_click.get("unix_time"))
                if m_stamp != ss.last_minimap_stamp and mini_click.get("width") and mini_click.get("height"):
                    ss.last_minimap_stamp = m_stamp
                    ss.pending_updates = {
                        "pan_x": int(round(100.0 * mini_click["x"] / mini_click["width"])),
                        "pan_y": int(round(100.0 * mini_click["y"] / mini_click["height"])),
                    }
                    st.rerun()

        st.subheader("Datasets & Live Coordinates")
        ds_ids = [d["id"] for d in ss.datasets]
        active_pos = ds_ids.index(ss.active_id) if ss.active_id in ds_ids else 0
        id_map = {d["id"]: f"{d['name']} ({len(d['pix'])} pts)" for d in ss.datasets}
        sel_key = f"ds_picker_{ss.combined_ver}"
        st.selectbox(
            "Active dataset (new clicks added here)",
            options=ds_ids,
            index=active_pos,
            key=sel_key,
            format_func=lambda did: id_map[did],
            on_change=lambda k=sel_key: setattr(st.session_state, "active_id", st.session_state[k]),
        )
        ds = get_active_dataset()

        nc1, nc2 = st.columns([4, 1])
        nc1.text_input(
            "Dataset name",
            value=ds["name"],
            key=f"ds_name_{ds['id']}",
            on_change=cb_rename_dataset,
            args=(ds["id"],),
        )
        nc2.color_picker(
            "Colour",
            value=ds["color"],
            key=f"ds_color_{ds['id']}",
            on_change=cb_recolor_dataset,
            args=(ds["id"],),
        )

        dc1, dc2 = st.columns(2)
        dc1.button("➕ New Dataset", on_click=cb_add_dataset, width="stretch")
        dc2.button("🗑 Delete Dataset", on_click=cb_delete_dataset, width="stretch")

        st.markdown(
            f"<div style='height:8px;border:2px solid #0f172a;border-radius:0px;background:{ds['color']};margin:6px 0 10px 0;'></div>",
            unsafe_allow_html=True,
        )

        if cal is None:
            st.info(
                "Complete **Step 2 · Axis Calibration** (`O`, `X`, `Y`) to view and edit calibrated $(x, y)$ coordinates."
            )
            if ds["pix"]:
                st.caption(f"{len(ds['pix'])} uncalibrated pixel point(s) queued in `{ds['name']}`.")
        else:
            st.caption(
                f"**Live editable table for `{ds['name']}`** — edit any coordinate, add a row (`+`), "
                "or delete rows and the markers on the graph update automatically."
            )
            if render_single_dataset_editor(ds, cal, xlabel, ylabel, key_prefix="active_editor"):
                st.rerun()

    # ---- Bottom Section: Multi-Dataset CSV Export & Verification ---------- #
    st.divider()
    st.subheader("Export & Verify Digitized Data")

    if cal is None:
        st.caption("Once your axes are calibrated, the full multi-dataset CSV table, live CSV preview, verification plot, and download button appear here.")
        return

    total_pts = sum(len(d["pix"]) for d in ss.datasets)
    ex1, ex2, ex3, ex4 = st.columns([1.6, 1.4, 1.3, 1.7])

    csv_fname = ex2.text_input("CSV filename", key="csv_filename", label_visibility="collapsed", placeholder="digitized_data.csv")
    if not csv_fname.strip().lower().endswith(".csv"):
        csv_fname = (csv_fname.strip() or "digitized_data") + ".csv"

    sort_by_x = ex3.checkbox("Sort CSV rows by x", value=False, help="Keep unchecked to preserve exact click order, or check to sort each dataset by ascending x.")
    include_empty = ex4.checkbox("Include empty datasets", value=False)

    csv_text = build_csv(ss.datasets, cal, xlabel, ylabel, sort_by_x=sort_by_x, include_empty=include_empty)

    ex1.download_button(
        "⬇ Download CSV",
        data=csv_text,
        file_name=csv_fname,
        mime="text/csv",
        type="primary",
        width="stretch",
        disabled=(total_pts == 0 and not include_empty),
    )

    tab_csv_table, tab_csv_raw, tab_verify, tab_session = st.tabs([
        "📋 All Datasets CSV Table (Live Editable)",
        "📄 Exact CSV File Preview",
        "📈 Verification Plot & Curve Stats",
        "💾 Save Session",
    ])

    with tab_csv_table:
        st.caption(
            "Side-by-side table of **all datasets** in real time. Edit any cell, add rows, or clear rows — "
            "the corresponding click marks on the graph update automatically."
        )
        if render_combined_csv_editor(ss.datasets, cal, xlabel, ylabel):
            st.rerun()

    with tab_csv_raw:
        if total_pts == 0 and not include_empty:
            st.info("Click points on the graph in **2. Digitize Points** mode to populate the CSV file.")
        else:
            st.caption("Row 1: Dataset names · Row 2: Axis labels · Row 3+: Calibrated (x, y) data values")
            st.code(csv_text, language="csv")

    with tab_verify:
        render_verification_section(cal, ss.datasets, xlabel, ylabel)

    with tab_session:
        st.caption("Save your image, axis calibration, and all datasets into a single `.npz` archive so you can resume later from the sidebar.")
        st.download_button(
            "💾 Download Session Archive (.npz)",
            data=serialize_session(ss),
            file_name="plot_digitizer_session.npz",
            mime="application/octet-stream",
        )


if __name__ == "__main__":
    main()
