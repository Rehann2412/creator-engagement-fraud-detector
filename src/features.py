"""Pandas feature engineering for engagement ratios and rolling 7-post volatility."""

from __future__ import annotations

import numpy as np
import pandas as pd


def engineer_post_features(posts_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-post engagement ratios and per-creator rolling 7-post coefficient of variation."""
    required = {"creator_id", "post_idx", "views", "likes", "comments"}
    missing = required - set(posts_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = posts_df.sort_values(["creator_id", "post_idx"]).copy()
    safe_views = np.maximum(df["views"].to_numpy(dtype=np.float64), 1.0)
    safe_comments = np.maximum(df["comments"].to_numpy(dtype=np.float64), 1.0)

    df["like_to_view"] = df["likes"].to_numpy(dtype=np.float64) / safe_views
    df["comment_to_view"] = df["comments"].to_numpy(dtype=np.float64) / safe_views
    df["like_to_comment"] = df["likes"].to_numpy(dtype=np.float64) / safe_comments

    # Compute rolling 7-post volatility strictly within each creator_id group.
    grouped = df.groupby("creator_id", sort=False)["like_to_view"]
    roll_mean = grouped.transform(lambda s: s.rolling(window=7, min_periods=3).mean())
    roll_std = grouped.transform(lambda s: s.rolling(window=7, min_periods=3).std(ddof=0))
    df["rolling_7_cv"] = np.where(roll_mean > 1e-9, roll_std / roll_mean, 0.0)
    return df


def aggregate_creator_profiles(post_features_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate post-level engagement signals into creator-level fraud detection features."""
    agg_spec: dict[str, tuple[str, str]] = {
        "niche": ("niche", "first"),
        "followers": ("followers", "first"),
        "post_count": ("post_idx", "count"),
        "median_views": ("views", "median"),
        "max_views": ("views", "max"),
        "median_like_to_view": ("like_to_view", "median"),
        "min_like_to_view": ("like_to_view", "min"),
        "max_like_to_view": ("like_to_view", "max"),
        "median_comment_to_view": ("comment_to_view", "median"),
        "min_comment_to_view": ("comment_to_view", "min"),
        "max_comment_to_view": ("comment_to_view", "max"),
        "median_like_to_comment": ("like_to_comment", "median"),
        "mean_rolling_7_cv": ("rolling_7_cv", "mean"),
        "max_rolling_7_cv": ("rolling_7_cv", "max"),
    }
    if "true_regime" in post_features_df.columns:
        agg_spec["true_regime"] = ("true_regime", "first")
    if "is_fraud_ground_truth" in post_features_df.columns:
        agg_spec["is_fraud_ground_truth"] = ("is_fraud_ground_truth", "first")

    profiles = post_features_df.groupby("creator_id", as_index=False).agg(**agg_spec)
    profiles["spike_ratio"] = profiles["max_views"] / np.maximum(profiles["median_views"], 1.0)
    profiles["log_median_views"] = np.log10(np.maximum(profiles["median_views"], 1.0))
    return profiles
