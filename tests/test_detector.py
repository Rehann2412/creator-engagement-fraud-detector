"""Unit and statistical invariant tests for Creator Engagement Fraud & Anomaly Detector."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.detector import (
    compute_modified_zscore_mad,
    compute_zscore,
    score_and_classify_profiles,
)
from src.features import aggregate_creator_profiles, engineer_post_features


def test_rolling_volatility_isolated_per_creator():
    rows = []
    for idx in range(5):
        rows.append(
            {
                "creator_id": "A",
                "post_idx": idx,
                "niche": "Tech",
                "followers": 10000,
                "views": 1000,
                "likes": 50,
                "comments": 5,
            }
        )
    for idx in range(5):
        rows.append(
            {
                "creator_id": "B",
                "post_idx": idx,
                "niche": "Tech",
                "followers": 10000,
                "views": 1000,
                "likes": 50 if idx % 2 == 0 else 400,
                "comments": 5,
            }
        )
    df = engineer_post_features(pd.DataFrame(rows))
    cv_a = df.loc[df["creator_id"] == "A", "rolling_7_cv"]
    cv_b = df.loc[df["creator_id"] == "B", "rolling_7_cv"]
    assert np.allclose(cv_a, 0.0)
    assert cv_b.max() > 0.4


def test_mad_handles_zero_variance_safely():
    constant = np.array([1.0, 1.0, 1.0, 1.0])
    assert np.allclose(compute_modified_zscore_mad(constant), 0.0)
    assert np.allclose(compute_zscore(constant), 0.0)


def test_mad_resists_extreme_outliers_better_than_zscore():
    normal = np.full(40, 5.0) + np.linspace(-0.2, 0.2, 40)
    outliers = np.array([65.0, 72.0, 80.0])
    combined = np.concatenate([normal, outliers])
    z = compute_zscore(combined)
    mad = compute_modified_zscore_mad(combined)
    # Outliers should produce far higher MAD Modified Z-scores than inflated-std Z-scores.
    assert mad[-1] > z[-1]
    assert np.all(mad[-3:] > 10.0)


def test_end_to_end_flags_obvious_engagement_pod():
    posts = []
    for cid in range(30):
        for p in range(8):
            is_pod = cid == 29
            posts.append(
                {
                    "creator_id": f"C_{cid}",
                    "post_idx": p,
                    "niche": "Tech",
                    "followers": 20000,
                    "views": 5000,
                    "likes": 2200 if is_pod else 250,
                    "comments": 350 if is_pod else 28,
                    "true_regime": "engagement_pod_fraud" if is_pod else "consistent_organic",
                    "is_fraud_ground_truth": is_pod,
                }
            )
    feat = engineer_post_features(pd.DataFrame(posts))
    prof = aggregate_creator_profiles(feat)
    scored, bench = score_and_classify_profiles(prof)
    pod_row = scored.loc[scored["creator_id"] == "C_29"].iloc[0]
    assert bool(pod_row["flagged_mad"]) is True
    assert pod_row["roi_tier"] == "Flagged / High-Risk"
    assert bench["modified_zscore_mad"]["recall"] == 1.0


def test_zero_views_and_single_post_creator_are_finite():
    df = pd.DataFrame(
        [
            {"creator_id": "ZERO", "post_idx": 0, "views": 0, "likes": 0, "comments": 0},
            {"creator_id": "ONE", "post_idx": 0, "views": 1000, "likes": 50, "comments": 0},
        ]
    )
    feat = engineer_post_features(df)
    for col in ("like_to_view", "comment_to_view", "like_to_comment", "rolling_7_cv"):
        assert np.all(np.isfinite(feat[col].to_numpy(dtype=float)))
    assert feat.loc[feat["creator_id"] == "ONE", "rolling_7_cv"].iloc[0] == 0.0
