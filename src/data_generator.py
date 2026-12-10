"""Reproducible longitudinal creator telemetry generator and CSV loader."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

NICHES = ("Tech & AI", "Finance", "Lifestyle", "Gaming", "Education", "Fitness")


def generate_creator_posts(
    output_csv: Path,
    n_profiles: int = 1500,
    posts_per_creator: int = 15,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic 1,500-profile (22,500-post) benchmark creator dataset."""
    if output_csv.exists():
        existing = pd.read_csv(output_csv)
        if existing["creator_id"].nunique() == n_profiles:
            return existing

    rng = np.random.default_rng(seed)

    # Assign creator behavioral archetypes: 72% organic, 10% viral, 10% view-bot, 8% pod fraud.
    regimes = rng.choice(
        ["consistent_organic", "legitimate_viral", "view_bot_spike", "engagement_pod_fraud"],
        size=n_profiles,
        p=[0.72, 0.10, 0.10, 0.08],
    )
    followers = np.exp(rng.normal(loc=np.log(28_000), scale=1.05, size=n_profiles)).astype(np.int64)
    followers = np.clip(followers, 2_500, 1_500_000)
    niches = rng.choice(NICHES, size=n_profiles)

    rows: list[dict[str, object]] = []
    for cid in range(n_profiles):
        regime = str(regimes[cid])
        f_count = int(followers[cid])
        niche = str(niches[cid])
        is_fraud = regime in ("view_bot_spike", "engagement_pod_fraud")

        base_reach_rate = float(rng.uniform(0.18, 0.45))
        base_like_rate = float(rng.uniform(0.042, 0.075))
        base_comment_rate = float(rng.uniform(0.0035, 0.0085))

        for post_idx in range(posts_per_creator):
            views = max(250, int(f_count * base_reach_rate * rng.lognormal(0.0, 0.25)))
            like_rate = base_like_rate * float(rng.lognormal(0.0, 0.14))
            comment_rate = base_comment_rate * float(rng.lognormal(0.0, 0.16))

            if regime == "legitimate_viral" and post_idx in (4, 10):
                # Genuine breakout reach: views spike and engagement scales, occasionally dipping slightly on passive reach.
                views = int(views * rng.uniform(4.5, 11.5))
                like_rate *= float(rng.uniform(0.45, 1.25))
                comment_rate *= float(rng.uniform(0.32, 1.35))
            elif regime == "view_bot_spike" and post_idx in (3, 7, 11, 12):
                # Purchased views inflate reach while real likes/comments lag (mix of strong & subtle bursts).
                views = int(views * rng.uniform(3.2, 16.0))
                like_rate *= float(rng.uniform(0.08, 0.42))
                comment_rate *= float(rng.uniform(0.05, 0.42))
            elif regime == "engagement_pod_fraud" and post_idx >= 5:
                # Engagement pods inflate likes and comments disproportionately vs. organic reach.
                like_rate = float(rng.uniform(0.10, 0.44))
                comment_rate = float(rng.uniform(0.014, 0.080))

            likes = max(5, int(round(views * like_rate)))
            comments = max(1, int(round(views * comment_rate)))

            rows.append(
                {
                    "creator_id": f"CR_{cid:04d}",
                    "post_idx": post_idx,
                    "niche": niche,
                    "followers": f_count,
                    "views": views,
                    "likes": likes,
                    "comments": comments,
                    "true_regime": regime,
                    "is_fraud_ground_truth": is_fraud,
                }
            )

    df = pd.DataFrame(rows)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    return df
