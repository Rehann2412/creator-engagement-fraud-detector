"""CLI entrypoint for Creator Engagement Fraud & Anomaly Detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_generator import generate_creator_posts
from src.detector import score_and_classify_profiles
from src.features import aggregate_creator_profiles, engineer_post_features
from src.plots import (
    plot_anomaly_scatter_bands,
    plot_roi_tier_boxplots,
    plot_zscore_vs_mad_benchmark,
)


def run_pipeline(
    root_dir: Path | None = None,
    input_csv: Path | None = None,
    n_profiles: int = 1500,
) -> dict[str, object]:
    """Run full feature engineering, MAD/Z-score scoring, ROI tiering, and plotting."""
    base = root_dir or Path(__file__).resolve().parent.parent
    data_dir = base / "data"
    reports_dir = base / "reports"
    figures_dir = reports_dir / "figures"

    if input_csv is not None:
        posts_df = pd.read_csv(input_csv)
    else:
        posts_df = generate_creator_posts(
            data_dir / "creator_posts.csv", n_profiles=n_profiles, posts_per_creator=15, seed=42
        )

    post_feat_df = engineer_post_features(posts_df)
    profiles_df = aggregate_creator_profiles(post_feat_df)
    scored_df, benchmark = score_and_classify_profiles(profiles_df)

    reports_dir.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(reports_dir / "creator_profiles_scored.csv", index=False)
    scored_df[scored_df["flagged_mad"]].to_csv(reports_dir / "flagged_profiles.csv", index=False)

    plot_anomaly_scatter_bands(scored_df, figures_dir / "01_anomaly_scatter_bands.png")
    plot_roi_tier_boxplots(scored_df, figures_dir / "02_roi_tier_distribution_boxplots.png")
    plot_zscore_vs_mad_benchmark(benchmark, figures_dir / "03_zscore_vs_mad_benchmark.png")

    summary = {
        "total_profiles": int(len(scored_df)),
        "total_posts": int(len(post_feat_df)),
        "flagged_mad_count": int(scored_df["flagged_mad"].sum()),
        "flagged_zscore_count": int(scored_df["flagged_zscore"].sum()),
        "roi_tier_counts": scored_df["roi_tier"].value_counts().to_dict(),
        "benchmark": benchmark,
    }
    (reports_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Detect anomalous creator engagement spikes.")
    parser.add_argument("--input", type=Path, default=None, help="Optional custom post-level CSV.")
    parser.add_argument("--profiles", type=int, default=1500, help="Number of benchmark profiles.")
    args = parser.parse_args()
    out = run_pipeline(input_csv=args.input, n_profiles=args.profiles)
    print(json.dumps(out, indent=2))
