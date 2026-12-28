"""Using the app without an account.

The workspace is only in the server's memory while a window is open (see
``storage.start_here``). After every change the browser fetches a sealed copy
and keeps it; when it comes back, it sends that copy. This file connects both.
"""

from __future__ import annotations

import io
import secrets
import threading
import time
import zipfile
from pathlib import Path

import streamlit as st

import storage

available = False  # set by server.py, which hands out and takes in the copies

COOKIE = "docuask_here"  # says only that this browser has a copy
WEB = Path(__file__).with_name("web")
PDFJS = "6.5.438"  # the version of pdfjs-dist in web/pdf.mjs.gz and web/pdf.worker.mjs.gz
_TICKET_SECONDS = 60.0
_tickets: dict[str, tuple[str, str, float]] = {}  # (workspace, token, deadline)
_lock = threading.Lock()


def offered() -> bool:
    """Whether someone can start without an account."""
    return available and storage.sign_up_rules().trying


# ---------------------------------------------------------------------------
# Adding files: the browser reads PDFs and sends their text (web/pick.js)
# ---------------------------------------------------------------------------

NO_ROOM = ("the server has no room to read this right now. Try a smaller file, "
           "or again in a few minutes")
_KEEP_SECONDS = 600.0
_codes: dict[str, tuple[str, float]] = {}  # who may send files: (workspace, deadline)
_files: dict[str, tuple[str, str, str, bytes, float]] = {}  # workspace, name, kind, data, deadline


def upload_code(workspace_id: str) -> str:
    """For a page that may add files to this workspace. Its rights are checked
    again when the files are saved."""
    kept = st.session_state.get("_upload_code")
    if not kept or kept[0] != workspace_id:
        kept = st.session_state["_upload_code"] = (workspace_id, secrets.token_urlsafe(24))
    with _lock:
        for old in [c for c, (_w, deadline) in _codes.items() if deadline < time.monotonic()]:
            del _codes[old]
        _codes[kept[1]] = (workspace_id, time.monotonic() + 86400)
    return kept[1]


def knows(code: str) -> bool:
    return _codes.get(code, ("", 0.0))[1] > time.monotonic()


def room_for(size: int, kind: str) -> bool:
    """Whether this many bytes can be taken in and read. Reading a PDF needs a
    process of its own, everything else some copies of the text."""
    storage.close_forgotten()
    need = 4 * size if kind == "text" else 3 * size + 110_000_000 * (size > 1_000_000)
    return need < storage.free_memory()


def keep_file(code: str, name: str, kind: str, data: bytes) -> str:
    """Keep a file in memory until its page asks for it; returns a ticket."""
    ticket = secrets.token_urlsafe(24)
    with _lock:
        for old in [t for t, kept in _files.items() if kept[4] < time.monotonic()]:
            del _files[old]
        _files[ticket] = (_codes[code][0], name, kind, data, time.monotonic() + _KEEP_SECONDS)
    return ticket


def take_file(ticket: str, workspace_id: str) -> tuple[str, bytes] | None:
    """(kind, data), once and only for the workspace it was sent to."""
    with _lock:
        kept = _files.get(ticket)
        if kept is None or kept[0] != workspace_id or kept[4] < time.monotonic():
            return None
        del _files[ticket]
    return kept[2], kept[3]


def check_unzipped(name: str, data: bytes) -> None:
    """Word and Excel files can be a thousand times larger than they look."""
    if name.lower().endswith((".docx", ".xlsx")):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as inside:
                size = sum(part.file_size for part in inside.infolist())
        except zipfile.BadZipFile:
            return  # reading it says what is wrong
        if 5 * size > storage.free_memory():
            raise ValueError(NO_ROOM)


def pdf_file(name: str) -> tuple[bytes, dict[str, str]] | None:
    """The PDF reader for the browser (PDF.js), with its headers."""
    if name not in ("pdf.mjs", "pdf.worker.mjs"):
        return None
    return (WEB / f"{name}.gz").read_bytes(), {
        "Content-Type": "text/javascript; charset=utf-8", "Content-Encoding": "gzip",
        "X-Content-Type-Options": "nosniff",
        "Cache-Control": "public, max-age=31536000, immutable"}  # the address has the version


_picker = st.components.v2.component(
    "docuask_pick",
    html='<div class="pick"><button type="button">Choose files</button>'
         '<input type="file" multiple hidden aria-label="Files to add">'
         '<p class="now" role="status" hidden></p><progress max="1" hidden></progress>'
         '<p class="hint">Or drop them here. PDF, Word, text, spreadsheets. '
         "Most PDFs are read on your own computer.</p></div>",
    css=(WEB / "pick.css").read_text(), js=(WEB / "pick.js").read_text(),
)


def pick_files(key: str, workspace_id: str, types: list[str], old_fonts: str) -> list[dict]:
    """Let someone add files; returns [{name, ticket or error}] once they are sent."""
    result = _picker(
        key=key, on_picked_change=lambda: None,
        data={"code": upload_code(workspace_id), "types": types, "version": PDFJS,
              "oldFonts": old_fonts},
    )
    picked = getattr(result, "picked", None)
    files = picked.get("files") if isinstance(picked, dict) else None
    return [f for f in files or [] if isinstance(f, dict)][:200]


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
    js=(WEB / "here.js").read_text(),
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
