"""FastAPI endpoint tests for the Creator Engagement Fraud & Anomaly Detector UI."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.api import app

client = TestClient(app)


def test_overview_and_rescore_endpoints():
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    assert health_resp.json() == {"status": "ok"}

    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "Creator Engagement Fraud" in html_resp.text

    ov = client.get("/api/overview")
    assert ov.status_code == 200
    data = ov.json()
    assert data["total_profiles"] == 1500
    assert data["flagged_mad_count"] == 271

    re = client.post(
        "/api/score",
        json={"mad_threshold": 4.0, "z_threshold": 3.0, "cv_cutoff": 0.45},
    )
    assert re.status_code == 200
    assert re.json()["total_profiles"] == 1500


def test_creator_filter_timeline_and_csv_upload():
    lst = client.get("/api/creators?tier=Flagged%20/%20High-Risk&limit=5")
    assert lst.status_code == 200
    items = lst.json()["items"]
    assert len(items) > 0
    cid = items[0]["creator_id"]

    tl = client.get(f"/api/creators/{cid}")
    assert tl.status_code == 200
    assert len(tl.json()["posts"]) == 15

    csv_payload = (
        "creator_id,post_idx,views,likes,comments\n"
        "X1,0,1000,50,5\nX1,1,1100,55,6\nX1,2,1050,52,5\n"
        "X2,0,1000,50,5\nX2,1,1200,480,95\nX2,2,1100,450,88\n"
    )
    up = client.post("/api/upload-csv", json={"csv_text": csv_payload})
    assert up.status_code == 200
    assert up.json()["total_profiles"] == 2


def test_missing_creator_and_invalid_csv_return_clean_errors():
    missing = client.get("/api/creators/DOES_NOT_EXIST_999")
    assert missing.status_code == 404

    bad_csv = client.post("/api/upload-csv", json={"csv_text": "col_a,col_b,col_c\n1,2,3\n4,5,6\n"})
    assert bad_csv.status_code == 400
