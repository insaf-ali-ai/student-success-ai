import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

import api  # noqa: E402

client = TestClient(api.app)
GOOD = dict(prev_attempts=0, studied_credits=60, education_level=2, registered_days_before_start=30, total_clicks=600,
            active_days=30, clicks_last_14d=80, clicks_prev_14d=90, days_since_last_activity=2, assessments_due=2,
            assessments_submitted=2, avg_score=75.0, late_submissions=0)


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_score_one_and_batch():
    r = client.post("/v1/score", json={"student_id": "A1", "week": 12, "values": GOOD})
    assert r.status_code == 200 and 0 <= r.json()["risk_probability"] <= 1
    weak = dict(GOOD, total_clicks=20, active_days=2, days_since_last_activity=60, assessments_submitted=0)
    b = client.post("/v1/score/batch", json={"week": 12, "students": [GOOD, weak, dict(GOOD, avg_score=500)]}).json()
    assert len(b["scored"]) == 2 and len(b["rejected"]) == 1
    assert b["scored"][1]["risk_probability"] > b["scored"][0]["risk_probability"]


def test_api_key(monkeypatch):
    monkeypatch.setenv("API_KEY", "secret")
    assert client.post("/v1/score", json={"values": GOOD}).status_code == 401
    assert client.post("/v1/score", json={"values": GOOD}, headers={"X-API-Key": "secret"}).status_code == 200
