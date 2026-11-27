"""Local prediction history (SQLite, standard library only)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime

import pandas as pd

from . import config


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT NOT NULL,
        student_ref TEXT,
        source TEXT,
        week INTEGER,
        risk_probability REAL,
        risk_tier TEXT,
        model_version TEXT,
        inputs_json TEXT)""")
    return con


def save(rows: list[dict], source: str, week: int) -> int:
    """rows: dicts with student_ref, risk_probability, risk_tier, inputs (dict)."""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    data = [(now, str(r.get("student_ref") or ""), source, int(week), float(r["risk_probability"]),
             r["risk_tier"], config.VERSION, json.dumps(r.get("inputs", {}), default=float)) for r in rows]
    with _connect() as con:
        con.executemany("""INSERT INTO predictions (created_at, student_ref, source, week, risk_probability,
                           risk_tier, model_version, inputs_json) VALUES (?,?,?,?,?,?,?,?)""", data)
    return len(data)


def load(limit: int = 2000) -> pd.DataFrame:
    with _connect() as con:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", con, params=(limit,))


def clear() -> None:
    with _connect() as con:
        con.execute("DELETE FROM predictions")
