import pytest

from student_success import auth, cases, config


@pytest.fixture(autouse=True)
def temp_db(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "t.db")


def _row(ref="S1", tier="High", week=12):
    return dict(student_ref=ref, course_id="AAA", week=week, risk_probability=0.9, risk_tier=tier, model_tier="core")


def test_create_deduplicate_update_and_kpis():
    assert cases.create_cases([_row("S1"), _row("S2", "Medium")], "tester") == 2
    assert cases.create_cases([_row("S1")], "tester") == 0          # duplicate active case skipped
    df = cases.list_cases()
    assert df.iloc[0]["risk_tier"] == "High"                         # sorted by priority
    cid = int(df.iloc[0]["id"])
    assert cases.update_cases([{"id": cid, "status": "Resolved", "advisor": "Dr. A"}], "tester") == 1
    assert cases.update_cases([{"id": cid, "status": "Resolved", "advisor": "Dr. A"}], "tester") == 0   # no change
    assert cases.create_cases([_row("S1")], "tester") == 1           # allowed again once resolved
    k = cases.kpis()
    assert k["resolved_30d"] == 1 and k["open"] == 2
    assert len(cases.events(cid)) == 2 and len(cases.audit_log()) >= 2


def test_password_hashing():
    h = auth.hash_password("correct horse")
    assert auth.verify_password("correct horse", h) and not auth.verify_password("wrong", h)
    assert h != auth.hash_password("correct horse")                  # salted


def test_role_permissions():
    assert auth.can_write({"role": "admin"}) and auth.can_write({"role": "advisor"})
    assert not auth.can_write({"role": "viewer"})
