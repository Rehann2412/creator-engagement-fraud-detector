"""Matplotlib anomaly scatter bands, ROI tier boxplots, and Z-score vs. MAD benchmark plots."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _clean_axes(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.5, alpha=0.4)


def plot_anomaly_scatter_bands(scored_df: pd.DataFrame, out_path: Path) -> None:
    """Plot log10(Median Views) vs. Max Like-to-View (%) with shaded normal MAD bands."""
    fig, ax = plt.subplots(figsize=(9.0, 5.4), dpi=300)

    consistent = scored_df[~scored_df["flagged_mad"]]
    if "true_regime" in scored_df.columns:
        viral_clean = consistent[consistent["true_regime"] == "legitimate_viral"]
        organic_clean = consistent[consistent["true_regime"] != "legitimate_viral"]
    else:
        viral_clean = consistent.iloc[0:0]
        organic_clean = consistent
    flagged = scored_df[scored_df["flagged_mad"]]

    ltv_pct = scored_df["max_like_to_view"].to_numpy() * 100.0
    med_ltv = float(np.median(ltv_pct))
    mad_ltv = float(np.median(np.abs(ltv_pct - med_ltv))) / 0.6745

    band_2_low = max(0.0, med_ltv - 2.0 * mad_ltv)
    band_2_high = med_ltv + 2.0 * mad_ltv
    band_35_high = med_ltv + 3.5 * mad_ltv

    ax.axhspan(band_2_low, band_2_high, color="#10B981", alpha=0.14, label="Normal MAD Band (±2.0σ_MAD)")
    ax.axhspan(band_2_high, band_35_high, color="#F59E0B", alpha=0.10, label="Watch Zone (2.0–3.5σ_MAD)")

    ax.scatter(
        organic_clean["log_median_views"],
        organic_clean["max_like_to_view"] * 100.0,
        s=18,
        alpha=0.55,
        color="#2563EB",
        label=f"Consistent Organic ({len(organic_clean)})",
    )
    if len(viral_clean) > 0:
        ax.scatter(
            viral_clean["log_median_views"],
            viral_clean["max_like_to_view"] * 100.0,
            s=32,
            alpha=0.85,
            marker="^",
            color="#059669",
            label=f"Legitimate Viral ({len(viral_clean)})",
        )
    ax.scatter(
        flagged["log_median_views"],
        flagged["max_like_to_view"] * 100.0,
        s=28,
        alpha=0.80,
        marker="x",
        color="#DC2626",
        label=f"Flagged Anomalous ({len(flagged)})",
    )

    ax.set_title("Creator Anomaly Scatter Bands: Reach vs. Peak Like-to-View Ratio", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("log10(Median Views per Post)", fontsize=10.5)
    ax.set_ylabel("Peak Like-to-View Ratio (%)", fontsize=10.5)
    ax.set_ylim(0, max(float(np.max(ltv_pct)) * 1.22, 48))
    _clean_axes(ax)
    ax.legend(frameon=True, fontsize=8.3, loc="upper right", ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_roi_tier_boxplots(scored_df: pd.DataFrame, out_path: Path) -> None:
    """Plot distribution boxplots benchmarking Consistent High-ROI vs. Moderate vs. Flagged tiers."""
    tier_order = ["Consistent High-ROI", "Moderate / Emerging", "Flagged / High-Risk"]
    short_labels = ["Consistent\nHigh-ROI", "Moderate /\nEmerging", "Flagged /\nHigh-Risk"]
    colors = ["#059669", "#2563EB", "#DC2626"]

    metrics = [
        ("median_like_to_view", 100.0, "Median Like-to-View (%)"),
        ("median_comment_to_view", 100.0, "Median Comment-to-View (%)"),
        ("max_rolling_7_cv", 1.0, "Peak 7-Post Rolling CV"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.6), dpi=300)
    for ax, (col, scale, title) in zip(axes, metrics):
        data = [
            scored_df.loc[scored_df["roi_tier"] == t, col].to_numpy(dtype=np.float64) * scale
            for t in tier_order
        ]
        bp = ax.boxplot(data, patch_artist=True, showfliers=True, flierprops={"markersize": 3, "alpha": 0.45})
        for patch, c in zip(bp["boxes"], colors):
            patch.set_facecolor(c)
            patch.set_alpha(0.65)
        for med in bp["medians"]:
            med.set_color("#111827")
            med.set_linewidth(1.6)
        ax.set_title(title, fontsize=10.8, fontweight="bold")
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(short_labels, fontsize=8.6)
        _clean_axes(ax)

    fig.suptitle("Creator Engagement Distribution Across ROI Tiers", fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_zscore_vs_mad_benchmark(benchmark: dict[str, dict[str, float]], out_path: Path) -> None:
    """Plot Precision, Recall, and F1 comparison between classical Z-score and Modified Z-score (MAD)."""
    if "standard_zscore" not in benchmark or "modified_zscore_mad" not in benchmark:
        return

    metrics = ["precision", "recall", "f1_score"]
    labels = ["Precision", "Recall", "F1 Score"]
    z_vals = [benchmark["standard_zscore"][m] * 100.0 for m in metrics]
    mad_vals = [benchmark["modified_zscore_mad"][m] * 100.0 for m in metrics]

    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7.6, 4.6), dpi=300)
    b1 = ax.bar(x - width / 2, z_vals, width=width, label="Classical Z-Score (Mean/Std)", color="#9CA3AF")
    b2 = ax.bar(x + width / 2, mad_vals, width=width, label="Modified Z-Score (Median/MAD)", color="#059669")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2.0, h + 1.5, f"{h:.1f}%", ha="center", va="bottom", fontsize=9)

    ax.set_title("Skewed Telemetry Benchmark: Standard Z-Score vs. Robust MAD", fontsize=11.8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_ylim(0, 122)
    _clean_axes(ax)
    ax.legend(frameon=True, fontsize=8.8, loc="upper center", ncol=2)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
