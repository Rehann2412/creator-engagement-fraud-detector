---
title: Creator Engagement Fraud Detector
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: static
pinned: false
---

# Creator Engagement Fraud & Anomaly Detector

A pure **Python, NumPy, Pandas, and Matplotlib** statistical pipeline that detects anomalous creator engagement bursts (view-bots and engagement pods) across **1,500 creator profiles (22,500 longitudinal posts)** and benchmarks **robust Modified Z-Score (MAD)** against classical mean/std Z-Score.

## Problem Statement
Naive engagement averages (`likes / views`) fail on creator analytics for two reasons:
1. **Legitimate viral posts** produce sharp reach spikes, so raw view spikes alone trigger false fraud accusations.
2. **Right-skewed fraud outliers** inflate sample mean and standard deviation, masking moderate fraudsters under a classical Z-score.

This pipeline separates **consistent high-ROI creators**, **legitimate viral breakouts**, and **bot/pod-inflated profiles** using multi-signal Pandas feature engineering and Median Absolute Deviation (MAD) statistics in NumPy.

## Pipeline & Statistical Methods
1. **Longitudinal Feature Engineering (`src/features.py`):**
   - Computes per-post `like_to_view`, `comment_to_view`, and `like_to_comment` ratios in Pandas.
   - Tracks per-creator **7-post rolling coefficient of variation (`rolling_7_cv`)** strictly isolated inside `groupby("creator_id")` windows (zero cross-creator leakage).
2. **Robust Anomaly Scoring (`src/detector.py`):**
   - Compares classical **Z-score** (`(x - μ) / σ`) against **Iglewicz–Hoaglin Modified Z-Score (`0.6745 * (x - median) / MAD`)** on log-transformed engagement features.
   - Identifies **view-bot bursts** (collapsed comment-to-view ratios paired with high rolling CV) and **engagement pods** (disproportionately inflated like/comment ratios).
   - Segments creators into **Consistent High-ROI**, **Moderate / Emerging**, and **Flagged / High-Risk** tiers.

## Measured Benchmark Results (1,500 Profiles / 22,500 Posts)

| Detector Method | True Positives | False Positives | False Negatives | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|---:|
| Classical Z-Score (`Mean / Std`, `\|z\| >= 3.0`) | `172` | `0` | `110` | `100.0%` | `61.0%` | `0.758` |
| **Modified Z-Score (`Median / MAD`)** | **`271`** | **`0`** | **`11`** | **`100.0%`** | **`96.1%`** | **`0.980`** |

- **ROI Segmentation:** `1,098 Consistent High-ROI` | `131 Moderate / Emerging` | `271 Flagged / High-Risk`

## Visual Reports

![Creator Anomaly Scatter Bands](reports/figures/01_anomaly_scatter_bands.png)

![ROI Tier Engagement Distribution Boxplots](reports/figures/02_roi_tier_distribution_boxplots.png)

![Standard Z-Score vs. Modified Z-Score (MAD) Benchmark](reports/figures/03_zscore_vs_mad_benchmark.png)

## Quickstart

```bash
pip install -r requirements.txt
python -m pytest -v
python -m src.run_analysis
# Optional custom post-level CSV:
python -m src.run_analysis --input path/to/posts.csv

# Launch interactive web dashboard (http://127.0.0.1:8002)
python -m uvicorn src.api:app --reload --port 8002
```

## Live Deployment (Free Tier)
- **Hugging Face Spaces (Static SDK — Free Forever):** Create a Space choosing **Static → Blank** and push/sync this repository (`index.html` launches the dual-mode browser dashboard using the committed CSV telemetry).
- **Render (Full Python FastAPI Backend):** Create a new **Web Service** from this GitHub repo (`render.yaml` auto-configures `uvicorn src.api:app --host 0.0.0.0 --port $PORT` and `/health`).
