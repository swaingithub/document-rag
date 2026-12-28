"""Using the app without an account.

The workspace is only in the server's memory while a window is open (see
``storage.start_here``). After every change the browser fetches a sealed copy
and keeps it; when it comes back, it sends that copy. This file connects both.
"""

from __future__ import annotations

import secrets
import threading
import time
from pathlib import Path

import streamlit as st

import storage

available = False  # set by server.py, which hands out and takes in the copies

COOKIE = "docuask_here"  # says only that this browser has a copy
FILE_MB = 10  # one upload; server.py keeps files up to this size off the disk
_TICKET_SECONDS = 60.0
_tickets: dict[str, tuple[str, str, float]] = {}  # (workspace, token, deadline)
_lock = threading.Lock()


def offered() -> bool:
    """Whether someone can start without an account."""
    return available and storage.sign_up_rules().trying


def take_in(blob: bytes) -> str:
    """Open a copy that a browser sent; returns a ticket for its page."""
    workspace_id, token = storage.open_copy(blob)
    ticket = secrets.token_urlsafe(24)
    with _lock:
        for old in [t for t, kept in _tickets.items() if kept[2] < time.monotonic()]:
            del _tickets[old]
        _tickets[ticket] = (workspace_id, token, time.monotonic() + _TICKET_SECONDS)
    return ticket


def redeem(ticket: str) -> tuple[str, str] | None:
    """(workspace id, token), once."""
    with _lock:
        workspace_id, token, deadline = _tickets.pop(ticket, ("", "", 0.0))
    return (workspace_id, token) if deadline >= time.monotonic() else None


def saved() -> bool:
    """Whether this browser has a copy, as far as we know."""
    if "_here_saved" not in st.session_state:
        try:
            st.session_state["_here_saved"] = st.context.cookies.get(COOKIE) == "1"
        except Exception:
            st.session_state["_here_saved"] = False
    return available and st.session_state["_here_saved"]


_component = st.components.v2.component(
    "docuask_here", html="<span></span>",
    js=Path(__file__).with_name("web").joinpath("here.js").read_text(),
)


def ask_browser(task: str, workspace_id: str = "", code: str = "", version: str = "") -> dict:
    """Have the browser do something with its copy; returns its news, if any.

    look: is there one? | open: send the latest | save: fetch the copy with
    ``code`` | forget: delete the one of this workspace.
    """
    with st.container(key=f"here_{task}"):
        result = _component(
            key=f"here_part_{task}", on_news_change=lambda: None,
            data={"task": task, "id": workspace_id, "code": code, "version": version},
        )
    news = getattr(result, "news", None)
    return news if isinstance(news, dict) else {}
