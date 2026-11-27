"""Intervention case management and audit log (SQLite, standard library only)."""

from __future__ import annotations

import sqlite3
from datetime import date, datetime, timedelta

import pandas as pd

from . import config

STATUSES = ["Open", "In progress", "Resolved", "Dismissed"]
PRIORITY = {"High": 1, "Medium": 2, "Low": 3}


def _connect() -> sqlite3.Connection:
    con = sqlite3.connect(config.DB_PATH)
    con.execute("""CREATE TABLE IF NOT EXISTS cases (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, updated_at TEXT, student_ref TEXT, course_id TEXT,
        week INTEGER, risk_probability REAL, risk_tier TEXT, model_tier TEXT, status TEXT DEFAULT 'Open',
        priority INTEGER, advisor TEXT DEFAULT '', due_date TEXT, notes TEXT DEFAULT '', source TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS case_events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, case_id INTEGER, at TEXT, actor TEXT, action TEXT, detail TEXT)""")
    con.execute("""CREATE TABLE IF NOT EXISTS audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT, at TEXT, actor TEXT, action TEXT, detail TEXT)""")
    return con


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def audit(actor: str, action: str, detail: str = "") -> None:
    with _connect() as con:
        con.execute("INSERT INTO audit (at, actor, action, detail) VALUES (?,?,?,?)", (_now(), actor, action, detail))


def audit_log(limit: int = 500) -> pd.DataFrame:
    with _connect() as con:
        return pd.read_sql_query("SELECT at, actor, action, detail FROM audit ORDER BY id DESC LIMIT ?", con, params=(limit,))


def create_cases(rows: list[dict], actor: str, source: str = "manual") -> int:
    """rows: student_ref, course_id, week, risk_probability, risk_tier, model_tier. Skips duplicates still active."""
    created = 0
    with _connect() as con:
        for r in rows:
            dup = con.execute("SELECT 1 FROM cases WHERE student_ref=? AND IFNULL(course_id,'')=? AND week=? "
                              "AND status IN ('Open','In progress')",
                              (str(r["student_ref"]), str(r.get("course_id") or ""), int(r["week"]))).fetchone()
            if dup:
                continue
            days = 7 if r["risk_tier"] == "High" else 14
            cur = con.execute(
                """INSERT INTO cases (created_at, updated_at, student_ref, course_id, week, risk_probability, risk_tier,
                   model_tier, priority, due_date, source) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                (_now(), _now(), str(r["student_ref"]), str(r.get("course_id") or ""), int(r["week"]),
                 float(r["risk_probability"]), r["risk_tier"], r.get("model_tier", "core"), PRIORITY[r["risk_tier"]],
                 (date.today() + timedelta(days=days)).isoformat(), source))
            con.execute("INSERT INTO case_events (case_id, at, actor, action, detail) VALUES (?,?,?,?,?)",
                        (cur.lastrowid, _now(), actor, "created", f"risk {r['risk_probability']:.0%}"))
            created += 1
    if created:
        audit(actor, "cases_created", f"{created} cases ({source})")
    return created


def list_cases(status: list[str] | None = None) -> pd.DataFrame:
    with _connect() as con:
        df = pd.read_sql_query("SELECT * FROM cases ORDER BY priority, due_date, id", con)
    if status:
        df = df[df["status"].isin(status)]
    return df.reset_index(drop=True)


def update_cases(changes: list[dict], actor: str) -> int:
    """changes: dicts with id and any of status, advisor, due_date, notes."""
    n = 0
    with _connect() as con:
        for ch in changes:
            old = con.execute("SELECT status, advisor, due_date, notes FROM cases WHERE id=?", (int(ch["id"]),)).fetchone()
            if not old:
                continue
            new = {k: ch.get(k, v) for k, v in zip(("status", "advisor", "due_date", "notes"), old)}
            if tuple(new.values()) == tuple(old):
                continue
            con.execute("UPDATE cases SET status=?, advisor=?, due_date=?, notes=?, updated_at=? WHERE id=?",
                        (new["status"], new["advisor"] or "", new["due_date"], new["notes"] or "", _now(), int(ch["id"])))
            detail = "; ".join(f"{k}: {o} -> {v}" for (k, v), o in zip(new.items(), old) if v != o)
            con.execute("INSERT INTO case_events (case_id, at, actor, action, detail) VALUES (?,?,?,?,?)",
                        (int(ch["id"]), _now(), actor, "updated", detail))
            n += 1
    if n:
        audit(actor, "cases_updated", f"{n} cases")
    return n


def events(case_id: int) -> pd.DataFrame:
    with _connect() as con:
        return pd.read_sql_query("SELECT at, actor, action, detail FROM case_events WHERE case_id=? ORDER BY id DESC",
                                 con, params=(int(case_id),))


def kpis() -> dict:
    df = list_cases()
    if df.empty:
        return {"open": 0, "high_open": 0, "overdue": 0, "resolved_30d": 0, "by_status": {}}
    active = df[df["status"].isin(["Open", "In progress"])]
    today = date.today().isoformat()
    cutoff = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    return {"open": len(active), "high_open": int((active["risk_tier"] == "High").sum()),
            "overdue": int((active["due_date"].fillna("9999") < today).sum()),
            "resolved_30d": int(((df["status"] == "Resolved") & (df["updated_at"] >= cutoff)).sum()),
            "by_status": df["status"].value_counts().to_dict()}
