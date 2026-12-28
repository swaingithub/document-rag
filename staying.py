"""Staying signed in after closing or refreshing the page.

The browser keeps a random token in a cookie that scripts can't read; the
database keeps its hash. Signing out or changing the password ends it.

The opposite is here too: a window that nobody uses is closed after a while.
"""

from __future__ import annotations

import json
import secrets
import threading
import time
from pathlib import Path

import streamlit as st

COOKIE = "docuask_session"
DAYS = 14
SECONDS = DAYS * 86400.0
_CODE_SECONDS = 60.0

available = False  # set by server.py

_codes: dict[str, tuple[str, float]] = {}  # one-time code: (token, deadline)
_lock = threading.Lock()


def one_time_code(token: str) -> str:
    code = secrets.token_urlsafe(24)
    with _lock:
        for old in [c for c, (_t, deadline) in _codes.items() if deadline < time.monotonic()]:
            del _codes[old]
        _codes[code] = (token, time.monotonic() + _CODE_SECONDS)
    return code


def redeem(code: str) -> str | None:
    with _lock:
        token, deadline = _codes.pop(code, (None, 0.0))
    return token if deadline >= time.monotonic() else None


def send_cookie() -> None:
    """Have the browser fetch its cookie, until it has."""
    code = st.session_state.get("_cookie_code")
    if not code:
        return
    with _lock:
        waiting = code in _codes
    if not waiting:
        st.session_state.pop("_cookie_code")
        return
    st.html(
        "<script>fetch('session', {method: 'POST', headers: {'X-DocuAsk': '1'}, "
        f"body: {json.dumps(code)}}})</script>",
        unsafe_allow_javascript=True,
    )


REST_MINUTES = 10
REST_MINUTES_SIGNED_IN = 30  # for those who have to sign in again
_PAUSE = Path(__file__).with_name("web").joinpath("pause.js").read_text()
PAUSED_PAGE = Path(__file__).with_name("web") / "paused.html"


def pause_when_forgotten(*, easy: bool) -> None:
    """Close this window when nobody uses it, so that the server can sleep.

    ``easy``: coming back opens the same page without signing in.
    """
    if not available:
        return
    settings = json.dumps({"minutes": REST_MINUTES if easy else REST_MINUTES_SIGNED_IN,
                           "chat": st.session_state.get("chat_id", "")})
    st.html(f"<script>{{{_PAUSE.replace('SETTINGS', settings)}}}</script>",
            unsafe_allow_javascript=True)


def token() -> str:
    """The token this browser sent when it opened the page, or ""."""
    try:
        value = st.context.cookies.get(COOKIE)
    except Exception:
        return ""
    return value if isinstance(value, str) else ""
