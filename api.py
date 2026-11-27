"""
REST API for integrating the early-warning model with other systems (student portal, CRM, LMS plugins).

Run:  python -m uvicorn api:app --port 8000        (needs: pip install -r requirements-api.txt)
Docs: http://localhost:8000/docs

Set API_KEY to require the header  X-API-Key: <key>.
"""

from __future__ import annotations

import os
from typing import Optional

import pandas as pd
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from student_success import config
from student_success.engine import Engine
from student_success.features import ADV_FEATURES, BASE_FEATURES

app = FastAPI(title=config.APP_NAME, version=config.VERSION,
              description=f"Designed and developed by {config.AUTHOR}. Predicts the risk that a student fails or withdraws.")
_engine: Optional[Engine] = None


def engine() -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine()
    return _engine


def check_key(x_api_key: Optional[str] = Header(default=None)) -> None:
    key = os.environ.get("API_KEY")
    if key and x_api_key != key:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")


class StudentIn(BaseModel):
    student_id: Optional[str] = None
    week: int = Field(12, description=f"Course week; nearest of {config.CHECKPOINT_WEEKS} is used")
    values: dict[str, Optional[float]] = Field(..., description=f"Core inputs {BASE_FEATURES}; optional advanced {ADV_FEATURES}")


class BatchIn(BaseModel):
    week: int = 12
    students: list[dict]


def _score(rows: list[dict], week: int) -> list[dict]:
    eng = engine()
    df = pd.DataFrame(rows)
    try:
        res, notes = eng.prepare(df, week)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    scored = eng.score(res.clean, week)
    out = []
    for idx, r in scored.iterrows():
        out.append({"index": int(idx), "risk_probability": round(float(r["risk_probability"]), 4),
                    "risk_level": r["risk_tier"], "model_tier": r["model_tier"],
                    "outcome_probabilities": {o: round(float(r[f"p_{o.lower()}"]), 4) for o in config.OUTCOMES}})
    rejected = [{"index": int(i), "problem": p} for i, p in zip(res.problems.index, res.problems["problem"])]
    return [{"scored": out, "rejected": rejected, "week_used": eng.nearest_week(week)}]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": config.VERSION, "weeks": engine().weeks}


@app.post("/v1/score", dependencies=[Depends(check_key)])
def score_one(body: StudentIn) -> dict:
    result = _score([body.values], body.week)[0]
    if not result["scored"]:
        raise HTTPException(status_code=422, detail=result["rejected"])
    item = result["scored"][0]
    item.update(student_id=body.student_id, week_used=result["week_used"])
    return item


@app.post("/v1/score/batch", dependencies=[Depends(check_key)])
def score_batch(body: BatchIn) -> dict:
    if not body.students or len(body.students) > 5000:
        raise HTTPException(status_code=422, detail="Send between 1 and 5000 students.")
    return _score(body.students, body.week)[0]
