"""FastAPI backend serving the interactive Creator Engagement Fraud & Anomaly Detector UI."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.data_generator import generate_creator_posts
from src.detector import score_and_classify_profiles
from src.features import aggregate_creator_profiles, engineer_post_features

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = ROOT_DIR / "frontend"

app = FastAPI(title="Creator Engagement Fraud & Anomaly Detector", version="1.0.0")
if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

_CUSTOM_STATE: dict[str, object] = {}


class ScoreRequest(BaseModel):
    mad_threshold: float = Field(default=3.5, ge=2.0, le=6.0)
    z_threshold: float = Field(default=3.0, ge=1.5, le=5.0)
    cv_cutoff: float = Field(default=0.45, ge=0.15, le=1.0)


class CsvUploadRequest(BaseModel):
    csv_text: str = Field(..., min_length=20, max_length=2_000_000)
    mad_threshold: float = Field(default=3.5, ge=2.0, le=6.0)
    z_threshold: float = Field(default=3.0, ge=1.5, le=5.0)
    cv_cutoff: float = Field(default=0.45, ge=0.15, le=1.0)


@lru_cache(maxsize=1)
def _default_data() -> dict[str, pd.DataFrame]:
    posts_df = generate_creator_posts(
        ROOT_DIR / "data" / "creator_posts.csv", n_profiles=1500, posts_per_creator=15, seed=42
    )
    post_feat_df = engineer_post_features(posts_df)
    profiles_df = aggregate_creator_profiles(post_feat_df)
    return {"posts": post_feat_df, "profiles": profiles_df}


def _active_data() -> dict[str, pd.DataFrame]:
    if "posts" in _CUSTOM_STATE and "profiles" in _CUSTOM_STATE:
        return _CUSTOM_STATE  # type: ignore[return-value]
    return _default_data()


def _build_score_payload(
    profiles_df: pd.DataFrame, mad_threshold: float, z_threshold: float, cv_cutoff: float
) -> dict[str, object]:
    scored_df, benchmark = score_and_classify_profiles(
        profiles_df, mad_threshold=mad_threshold, z_threshold=z_threshold, cv_cutoff=cv_cutoff
    )
    ltv_pct = scored_df["max_like_to_view"].to_numpy() * 100.0
    med_ltv = float(np.median(ltv_pct))
    mad_ltv = float(np.median(np.abs(ltv_pct - med_ltv))) / 0.6745

    scatter_cols = [
        "creator_id",
        "niche",
        "followers",
        "log_median_views",
        "max_like_to_view",
        "median_comment_to_view",
        "max_rolling_7_cv",
        "max_abs_mad_zscore",
        "flagged_mad",
        "roi_tier",
    ]
    if "true_regime" in scored_df.columns:
        scatter_cols.append("true_regime")

    scatter_rows = scored_df[scatter_cols].to_dict(orient="records")
    top_flagged = (
        scored_df[scored_df["flagged_mad"]]
        .sort_values("max_abs_mad_zscore", ascending=False)
        .head(40)[scatter_cols]
        .to_dict(orient="records")
    )

    return {
        "total_profiles": int(len(scored_df)),
        "flagged_mad_count": int(scored_df["flagged_mad"].sum()),
        "flagged_zscore_count": int(scored_df["flagged_zscore"].sum()),
        "roi_tier_counts": scored_df["roi_tier"].value_counts().to_dict(),
        "benchmark": benchmark,
        "mad_band": {
            "low": round(max(0.0, med_ltv - 2.0 * mad_ltv), 2),
            "high": round(med_ltv + 2.0 * mad_ltv, 2),
            "watch": round(med_ltv + 3.5 * mad_ltv, 2),
        },
        "scatter": scatter_rows,
        "top_flagged": top_flagged,
        "niches": sorted(scored_df["niche"].dropna().astype(str).unique().tolist()),
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness endpoint for Render and container health checks."""
    return {"status": "ok"}


@app.get("/")
def index() -> FileResponse:
    """Serve the interactive fraud detection dashboard."""
    return FileResponse(FRONTEND_DIR / "index.html")


@app.get("/api/overview")
def get_overview() -> dict[str, object]:
    """Return scored creator profiles, MAD bands, and Z-score vs. MAD benchmark."""
    _CUSTOM_STATE.clear()
    data = _active_data()
    return _build_score_payload(data["profiles"], mad_threshold=3.5, z_threshold=3.0, cv_cutoff=0.45)


@app.post("/api/score")
def rescore_profiles(req: ScoreRequest) -> dict[str, object]:
    """Re-score active creator profiles with updated MAD / Z-score / CV cutoffs."""
    data = _active_data()
    return _build_score_payload(
        data["profiles"],
        mad_threshold=req.mad_threshold,
        z_threshold=req.z_threshold,
        cv_cutoff=req.cv_cutoff,
    )


@app.get("/api/creators")
def list_creators(
    tier: str = "all",
    niche: str = "all",
    search: str = "",
    limit: int = 50,
    mad_threshold: float = 3.5,
    z_threshold: float = 3.0,
    cv_cutoff: float = 0.45,
) -> dict[str, object]:
    """Filter and return creator profiles for inspection."""
    data = _active_data()
    scored_df, _ = score_and_classify_profiles(
        data["profiles"], mad_threshold=mad_threshold, z_threshold=z_threshold, cv_cutoff=cv_cutoff
    )
    sub = scored_df
    if tier != "all":
        sub = sub[sub["roi_tier"] == tier]
    if niche != "all":
        sub = sub[sub["niche"] == niche]
    if search.strip():
        q = search.strip().lower()
        sub = sub[
            sub["creator_id"].str.lower().str.contains(q)
            | sub["niche"].str.lower().str.contains(q)
        ]
    sub = sub.sort_values("max_abs_mad_zscore", ascending=False).head(min(limit, 200))
    cols = [
        "creator_id",
        "niche",
        "followers",
        "median_views",
        "median_like_to_view",
        "median_comment_to_view",
        "max_rolling_7_cv",
        "max_abs_mad_zscore",
        "flagged_mad",
        "roi_tier",
    ]
    return {"items": sub[cols].to_dict(orient="records"), "total_matching": int(len(sub))}


@app.get("/api/creators/{creator_id}")
def get_creator_timeline(creator_id: str) -> dict[str, object]:
    """Return longitudinal post-level telemetry for one creator."""
    data = _active_data()
    posts_df = data["posts"]
    sub = posts_df[posts_df["creator_id"] == creator_id].sort_values("post_idx")
    if sub.empty:
        raise HTTPException(status_code=404, detail=f"Creator '{creator_id}' not found.")
    cols = ["post_idx", "views", "likes", "comments", "like_to_view", "comment_to_view", "rolling_7_cv"]
    return {
        "creator_id": creator_id,
        "niche": str(sub.iloc[0]["niche"]) if "niche" in sub.columns else "General",
        "followers": int(sub.iloc[0]["followers"]) if "followers" in sub.columns else 0,
        "posts": sub[cols].to_dict(orient="records"),
    }


@app.post("/api/upload-csv")
def upload_custom_csv(req: CsvUploadRequest) -> dict[str, object]:
    """Ingest a user-uploaded post-level CSV and run live anomaly scoring."""
    try:
        raw_df = pd.read_csv(io.StringIO(req.csv_text))
        if "niche" not in raw_df.columns:
            raw_df["niche"] = "Custom"
        if "followers" not in raw_df.columns:
            raw_df["followers"] = raw_df["views"]
        post_feat_df = engineer_post_features(raw_df)
        profiles_df = aggregate_creator_profiles(post_feat_df)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV format: {exc}") from exc

    _CUSTOM_STATE["posts"] = post_feat_df
    _CUSTOM_STATE["profiles"] = profiles_df
    return _build_score_payload(
        profiles_df,
        mad_threshold=req.mad_threshold,
        z_threshold=req.z_threshold,
        cv_cutoff=req.cv_cutoff,
    )


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend_root")
