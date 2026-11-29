# NE111 Term Project — Plot Digitizer

A single-page **Streamlit** web application for extracting calibrated $(x, y)$ coordinates from images of scientific and engineering graphs.

## Features
- **Image Upload:** Supports `png`, `jpg`/`jpeg`, `gif`, `tif`/`tiff`, `bmp`, and `webp` images in both **colour and greyscale** (including 16-bit scans, alpha transparency, and EXIF rotation), plus 4 built-in sample plots.
- **2-Phase Calibration & Digitizing:** 3-point affine calibration (`Origin O`, `X-axis point X`, `Y-axis point Y`) supporting **linear**, **semi-log**, and **log-log** axes while automatically correcting **rotated scans**.
- **Multiple Datasets & Editing:** Unlimited named datasets with distinct colours, undo, 1-pixel / sub-pixel nudge, optional ink-snapping, and dataset deletion.
- **Bonus — Precision Zoom:** Interactive `1×–12×` zoom, pan controls, `Click to Zoom` mode, and a clickable **Zoom Overview minimap**.
- **Bonus — Real-Time Bidirectional CSV Tables:** Live per-dataset and combined multi-dataset editable tables (`st.data_editor`) that automatically update markers on the graph when edited.
- **Standardized CSV Export:** Exports a two-header-row CSV file (Row 1: dataset names, Row 2: chosen $x$ and $y$ axis labels, Rows 3+: calibrated $x, y$ data).

## Run Locally
```bash
uv sync
uv run streamlit run app.py
```
