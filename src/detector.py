"""NumPy Z-score vs. Modified Z-score (MAD) anomaly detector and ROI tier classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd

MAD_CONSISTENCY_CONSTANT = 0.6745


def compute_zscore(values: np.ndarray) -> np.ndarray:
    """Compute classical mean/std Z-score safely."""
    arr = np.asarray(values, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr))
    if std < 1e-12:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mean) / std


def compute_modified_zscore_mad(values: np.ndarray) -> np.ndarray:
    """Compute robust Iglewicz-Hoaglin Modified Z-score using Median Absolute Deviation."""
    arr = np.asarray(values, dtype=np.float64)
    med = float(np.median(arr))
    abs_dev = np.abs(arr - med)
    mad = float(np.median(abs_dev))
    if mad < 1e-12:
        mean_ad = float(np.mean(abs_dev))
        if mean_ad < 1e-12:
            return np.zeros_like(arr, dtype=np.float64)
        return (arr - med) / (1.253314 * mean_ad)
    return MAD_CONSISTENCY_CONSTANT * (arr - med) / mad


def _binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum((~y_true) & y_pred))
    fn = int(np.sum(y_true & (~y_pred)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1_score": round(f1, 4),
    }


def score_and_classify_profiles(
    profiles_df: pd.DataFrame,
    mad_threshold: float = 3.5,
    z_threshold: float = 3.0,
    cv_cutoff: float = 0.45,
) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Score creator anomalies with both standard Z-score and MAD Modified Z-score, then assign ROI tiers."""
    df = profiles_df.copy()

    # Transform right-skewed engagement signals before scoring.
    signals = {
        "ltv": np.log1p(df["max_like_to_view"].to_numpy(dtype=np.float64) * 100.0),
        "ltv_low": np.log1p(df["min_like_to_view"].to_numpy(dtype=np.float64) * 100.0),
        "ctv": np.log1p(df["max_comment_to_view"].to_numpy(dtype=np.float64) * 100.0),
        "ctv_low": np.log1p(df["min_comment_to_view"].to_numpy(dtype=np.float64) * 100.0),
        "cv": np.log1p(df["max_rolling_7_cv"].to_numpy(dtype=np.float64) * 10.0),
    }

    z_abs_stack: list[np.ndarray] = []
    mad_abs_stack: list[np.ndarray] = []
    for name, arr in signals.items():
        z_vals = compute_zscore(arr)
        mad_vals = compute_modified_zscore_mad(arr)
        df[f"z_{name}"] = z_vals
        df[f"mad_{name}"] = mad_vals
        z_abs_stack.append(np.abs(z_vals))
        mad_abs_stack.append(np.abs(mad_vals))

    # Signed directional MAD signals distinguish view-bots (collapsed ratios + high CV) vs. pods (inflated ratios).
    df["max_abs_zscore"] = np.max(np.vstack(z_abs_stack), axis=0)
    df["max_abs_mad_zscore"] = np.max(np.vstack(mad_abs_stack), axis=0)

    df["flagged_zscore"] = df["max_abs_zscore"] >= z_threshold

    view_bot_signal = (df["mad_ctv_low"] <= -2.6) & (df["mad_cv"] >= 2.6)
    pod_signal = (df["mad_ltv"] >= mad_threshold) | (df["mad_ctv"] >= mad_threshold)
    extreme_mad_signal = df["max_abs_mad_zscore"] >= (mad_threshold + 0.8)
    df["flagged_mad"] = view_bot_signal | pod_signal | extreme_mad_signal

    # ROI Tier segmentation combining anomaly safety and engagement stability.
    high_roi_mask = (
        (~df["flagged_mad"])
        & (df["max_rolling_7_cv"] <= cv_cutoff)
        & (df["median_comment_to_view"] >= 0.004)
    )
    df["roi_tier"] = np.where(
        df["flagged_mad"],
        "Flagged / High-Risk",
        np.where(high_roi_mask, "Consistent High-ROI", "Moderate / Emerging"),
    )

    benchmark: dict[str, dict[str, float]] = {}
    if "is_fraud_ground_truth" in df.columns:
        y_true = df["is_fraud_ground_truth"].to_numpy(dtype=bool)
        benchmark["standard_zscore"] = _binary_metrics(y_true, df["flagged_zscore"].to_numpy(dtype=bool))
        benchmark["modified_zscore_mad"] = _binary_metrics(y_true, df["flagged_mad"].to_numpy(dtype=bool))

    return df, benchmark
