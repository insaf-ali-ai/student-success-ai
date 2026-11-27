"""Optional sign-in with roles (admin / advisor / viewer). Passwords are stored as PBKDF2 hashes."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets

import streamlit as st

from . import cases, config

USERS_PATH = config.ROOT / "users.json"
ROLES = ("admin", "advisor", "viewer")


def hash_password(password: str, iterations: int = 200_000) -> str:
    salt = secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), iterations).hex()
    return f"pbkdf2${iterations}${salt}${digest}"


def verify_password(password: str, stored: str) -> bool:
    try:
        _, iters, salt, digest = stored.split("$")
        test = hashlib.pbkdf2_hmac("sha256", password.encode(), salt.encode(), int(iters)).hex()
        return hmac.compare_digest(test, digest)
    except Exception:  # noqa: BLE001
        return False


def load_users() -> dict:
    if USERS_PATH.exists():
        try:
            return json.loads(USERS_PATH.read_text())
        except Exception:  # noqa: BLE001
            return {}
    return {}


def auth_enabled() -> bool:
    return bool(load_users()) or bool(os.environ.get("APP_PASSWORD"))


def authenticate(username: str, password: str) -> dict | None:
    users = load_users()
    u = users.get(username)
    if u and verify_password(password, u.get("hash", "")):
        return {"username": username, "role": u.get("role", "viewer")}
    shared = os.environ.get("APP_PASSWORD")
    if shared and not users and hmac.compare_digest(password, shared):
        return {"username": username or "user", "role": "admin"}
    return None


def login_gate(tr) -> dict:
    """Return the signed-in user, or stop the app with a sign-in form. Local mode needs no login."""
    if not auth_enabled():
        return {"username": "local", "role": "admin"}
    if st.session_state.get("user"):
        return st.session_state["user"]
    _, mid, _ = st.columns([1, 1.2, 1])
    with mid:
        st.markdown(f"## 🎓 {tr('login_title')}")
        with st.form("login"):
            name = st.text_input(tr("login_user"))
            pw = st.text_input(tr("password"), type="password")
            ok = st.form_submit_button(tr("login_btn"))
        if ok:
            user = authenticate(name.strip(), pw)
            if user:
                st.session_state["user"] = user
                cases.audit(user["username"], "login")
                st.rerun()
            cases.audit(name.strip() or "?", "login_failed")
            st.error(tr("login_wrong"))
    st.stop()


def can_write(user: dict) -> bool:
    return user.get("role") in ("admin", "advisor")
