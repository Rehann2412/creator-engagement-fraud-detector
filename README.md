---
title: Creator Engagement Fraud Detector
emoji: 🛡️
colorFrom: blue
colorTo: red
sdk: static
pinned: false
---

<div align="center">

# 🛡️ Creator Engagement Fraud & Anomaly Detector

**Pure Python, NumPy, Pandas & FastAPI pipeline for separating legitimate viral breakouts from view-bot and engagement-pod fraud across 1,500 creator profiles (22,500 longitudinal posts).**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.0%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![HF Spaces](https://img.shields.io/badge/Live%20Demo-HF%20Spaces-FFD21E?logo=huggingface&logoColor=black)](https://huggingface.co/spaces/rehanndev/creator-engagement-fraud-detector)

[Live Dashboard](https://huggingface.co/spaces/rehanndev/creator-engagement-fraud-detector) • [Benchmark Results](#measured-benchmark-results-1500-profiles--22500-posts) • [Architecture](#architecture--pipeline) • [API Reference](#api-reference) • [Quickstart](#quickstart)

</div>

---

## Why This Exists

Naive engagement averages (`likes / views`) fail on creator analytics for two reasons:
1. **Legitimate viral posts** produce sharp reach spikes, so raw view spikes alone trigger false fraud accusations.
2. **Right-skewed fraud outliers** inflate sample mean and standard deviation, masking moderate fraudsters under a classical Z-score.

This pipeline separates **consistent high-ROI creators**, **legitimate viral breakouts**, and **bot/pod-inflated profiles** using multi-signal Pandas feature engineering and Median Absolute Deviation (MAD) statistics in NumPy—without black-box ML libraries.

---

## Architecture & Pipeline

```mermaid
flowchart LR
    A["Post-Level Telemetry (22,500 posts / 1,500 creators)"] --> B["Longitudinal Feature Engineering (src/features.py)"]
    B --> B1["Ratios: like_to_view, comment_to_view, like_to_comment"]
    B --> B2["Per-Creator 7-Post Rolling CV (zero leakage)"]
    B1 & B2 --> C["Robust Anomaly Scoring (src/detector.py)"]
    C --> C1["Classical Z-Score vs. Modified Z-Score (MAD)"]
    C1 --> D["ROI Tier Segmentation"]
    D --> E["FastAPI Backend (src/api.py) & Static Dashboard (index.html)"]
```

1. **Longitudinal Feature Engineering (`src/features.py`):**
   - Computes per-post `like_to_view`, `comment_to_view`, and `like_to_comment` ratios in Pandas.
   - Tracks per-creator **7-post rolling coefficient of variation (`rolling_7_cv`)** strictly isolated inside `groupby("creator_id")` windows (zero cross-creator leakage).
2. **Robust Anomaly Scoring (`src/detector.py`):**
   - Compares classical **Z-score** (`(x - μ) / σ`) against **Iglewicz–Hoaglin Modified Z-Score (`0.6745 * (x - median) / MAD`)** on log-transformed engagement features.
   - Identifies **view-bot bursts** (collapsed comment-to-view ratios paired with high rolling CV) and **engagement pods** (disproportionately inflated like/comment ratios).
   - Segments creators into **Consistent High-ROI**, **Moderate / Emerging**, and **Flagged / High-Risk** tiers.

---

## Measured Benchmark Results (1,500 Profiles / 22,500 Posts)

| Detector Method | True Positives | False Positives | False Negatives | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|---:|---:|
| Classical Z-Score (`Mean / Std`, `\|z\| >= 3.0`) | `172` | `0` | `110` | `100.0%` | `61.0%` | `0.758` |
| **Modified Z-Score (`Median / MAD`)** | **`271`** | **`0`** | **`11`** | **`100.0%`** | **`96.1%`** | **`0.980`** |

- **ROI Segmentation:** `1,098 Consistent High-ROI` | `131 Moderate / Emerging` | `271 Flagged / High-Risk`

---

## Visual Reports

| Anomaly Scatter Bands | ROI Tier Distribution |
| :---: | :---: |
| ![Creator Anomaly Scatter Bands](reports/figures/01_anomaly_scatter_bands.png) | ![ROI Tier Engagement Distribution Boxplots](reports/figures/02_roi_tier_distribution_boxplots.png) |

| Z-Score vs. Modified Z-Score (MAD) Benchmark |
| :---: |
| ![Standard Z-Score vs. Modified Z-Score (MAD) Benchmark](reports/figures/03_zscore_vs_mad_benchmark.png) |

---

## API Reference

When running the FastAPI backend (`src/api.py`), the following endpoints are exposed:

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service health check |
| `GET` | `/` | Serves the interactive web dashboard (`index.html`) |
| `GET` | `/api/overview` | Returns summary metrics and benchmark comparisons |
| `POST` | `/api/score` | Re-scores creator profiles with custom threshold parameters |
| `GET` | `/api/creators` | Lists scored creators with filtering and pagination |
| `GET` | `/api/creators/{creator_id}` | Returns longitudinal post timeline for a single creator |
| `POST` | `/api/upload-csv` | Scores an uploaded custom post-level CSV payload |

---

## Project Structure

```text
creator-engagement-fraud-detector/
├── .github/workflows/hf-sync.yml   # Auto-syncs main branch to Hugging Face Spaces
├── data/                           # Synthetic / sample creator post datasets
├── frontend/                       # Dashboard assets (CSS/JS)
├── reports/
│   ├── figures/                    # Generated Matplotlib benchmark charts
│   ├── creator_profiles_scored.csv # Full scored creator profiles
│   ├── flagged_profiles.csv        # Flagged high-risk creators
│   └── summary_metrics.json        # Aggregate benchmark telemetry
├── src/
│   ├── api.py                      # FastAPI server & REST endpoints
│   ├── data_generator.py           # Longitudinal creator/post generator
│   ├── detector.py                 # Classical Z-Score & Modified Z-Score (MAD)
│   ├── features.py                 # Per-creator rolling CV & ratio features
│   ├── plots.py                    # Matplotlib figure generation
│   └── run_analysis.py             # CLI entrypoint for full pipeline
├── tests/                          # Pytest unit & API integration tests
├── Dockerfile                      # Containerized deployment spec
├── index.html                      # Dual-mode dashboard (static & FastAPI)
├── render.yaml                     # Render.com Web Service config
└── requirements.txt                # Python dependencies
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run test suite
python -m pytest -v

# 3. Run the statistical pipeline (or pass a custom CSV)
python -m src.run_analysis
python -m src.run_analysis --input path/to/posts.csv

# 4. Launch the interactive web dashboard (http://127.0.0.1:8002)
python -m uvicorn src.api:app --reload --port 8002
```

---

## Deployment

- **Hugging Face Spaces (Static SDK):** Automatically synced via `.github/workflows/hf-sync.yml` (`index.html` launches the browser dashboard directly from the committed CSV/JSON telemetry).
- **Render (Full Python FastAPI Backend):** `render.yaml` auto-configures `uvicorn src.api:app --host 0.0.0.0 --port $PORT` with `/health` monitoring.
- **Docker:** Build and run locally with `docker build -t fraud-detector . && docker run -p 8002:8000 fraud-detector`.

---

**Keywords:** `anomaly-detection` · `fraud-detection` · `creator-analytics` · `bot-detection` · `modified-z-score` · `mad` · `time-series` · `numpy` · `pandas` · `fastapi` · `data-science` · `python`
