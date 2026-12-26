"""Documents that stay in Google Drive: read once for their text, then linked.

Files shared with "Anyone with the link" need no setup. For files shared only
with chosen people, the app has a Google address of its own (a service
account): share the file with that address and the app can read it.

The file is downloaded to a temporary place, read, and deleted again.
"""

from __future__ import annotations

import html
import json
import os
import re
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from urllib.parse import parse_qs, unquote, urljoin, urlsplit

import requests

MAX_PDF_BYTES = 200_000_000
MAX_OTHER_BYTES = 25_000_000  # Word and Excel files are read as a whole
MAX_FOLDER_FILES = 50
MAX_SECONDS = 600
DEFAULT_CREDENTIALS_PATH = Path(__file__).parent / ".streamlit" / "drive-credentials.json"
CREDENTIALS_ENV_VAR = "GOOGLE_SERVICE_ACCOUNT_FILE"
CREDENTIALS_JSON_VAR = "GOOGLE_SERVICE_ACCOUNT_JSON"

API = "https://www.googleapis.com/drive/v3/files"
_ID = r"([A-Za-z0-9_-]{15,120})"

# Google's own formats are downloaded as the closest file the app can read:
# (address of a public copy, type for the API, file ending)
_EXPORTS = {
    "document": ("https://docs.google.com/document/d/{id}/export?format=docx",
                 "application/vnd.openxmlformats-officedocument.wordprocessingml.document", ".docx"),
    "spreadsheets": ("https://docs.google.com/spreadsheets/d/{id}/export?format=xlsx",
                     "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", ".xlsx"),
    "presentation": ("https://docs.google.com/presentation/d/{id}/export/pdf",
                     "application/pdf", ".pdf"),
}
_MIMES = {
    "application/vnd.google-apps.document": "document",
    "application/vnd.google-apps.spreadsheet": "spreadsheets",
    "application/vnd.google-apps.presentation": "presentation",
    "application/vnd.google-apps.folder": "folder",
}
SUFFIXES = {".pdf", ".docx", ".txt", ".csv", ".tsv", ".xlsx", ".png", ".jpg", ".jpeg", ".webp"}


class DriveError(Exception):
    """A problem to show to the person as it is."""


class NotShared(DriveError):
    pass


@dataclass(frozen=True)
class Item:
    """Something in Drive: ``kind`` is file, folder or one of Google's formats."""

    id: str
    kind: str
    name: str = ""
    resource_key: str = ""

    @property
    def url(self) -> str:
        """Where people open it. Drive decides whether they may."""
        if self.kind == "folder":
            address = f"https://drive.google.com/drive/folders/{self.id}"
        elif self.kind == "file":
            address = f"https://drive.google.com/file/d/{self.id}/view"
        else:
            address = f"https://docs.google.com/{self.kind}/d/{self.id}/edit"
        return address + (f"?resourcekey={self.resource_key}" if self.resource_key else "")


def parse_link(link: str) -> Item:
    parts = urlsplit((link or "").strip())
    if parts.scheme != "https" or parts.hostname not in ("drive.google.com", "docs.google.com"):
        raise DriveError("This is not a Google Drive link. Copy it in Drive with "
                         "Share, then Copy link.")
    query = parse_qs(parts.query)
    key = re.sub(r"[^A-Za-z0-9_-]", "", query.get("resourcekey", [""])[0])
    if "/d/e/" in parts.path:
        raise DriveError("This is a \"Publish to web\" link. Use Share, then Copy link, instead.")
    for pattern, kind in (
        (rf"/folders/{_ID}", "folder"), (rf"/file/(?:u/\d+/)?d/{_ID}", "file"),
        (rf"/(document|spreadsheets|presentation)/(?:u/\d+/)?d/{_ID}", ""),
    ):
        match = re.search(pattern, parts.path)
        if match:
            return Item(match.groups()[-1], kind or match.group(1), resource_key=key)
    wanted = re.fullmatch(_ID, query.get("id", [""])[0])
    if wanted:
        return Item(wanted.group(1), "file", resource_key=key)
    raise DriveError("No file or folder was found in this link.")


# ---------------------------------------------------------------------------
# The app's own Google address
# ---------------------------------------------------------------------------

def _credentials_info() -> dict | None:
    written = os.environ.get(CREDENTIALS_JSON_VAR, "").strip()
    path = Path(os.environ.get(CREDENTIALS_ENV_VAR) or DEFAULT_CREDENTIALS_PATH)
    try:
        if not written and path.exists():
            written = path.read_text(encoding="utf-8")
        info = json.loads(written) if written else None
        return info if isinstance(info, dict) and info.get("client_email") else None
    except (OSError, ValueError):
        return None


def app_address() -> str:
    """The Google address to share private files with, or "" when it isn't set up."""
    info = _credentials_info()
    return info["client_email"] if info else ""


def _signed_in():
    """A web session that signs in as the app."""
    from google.auth.transport.requests import AuthorizedSession
    from google.oauth2.service_account import Credentials

    return AuthorizedSession(Credentials.from_service_account_info(
        _credentials_info(), scopes=["https://www.googleapis.com/auth/drive.readonly"]))


def _api(session, address: str, **params) -> dict:
    reply = session.get(address, params={"supportsAllDrives": "true", **params}, timeout=30)
    if reply.status_code in (403, 404):
        raise NotShared
    reply.raise_for_status()
    return reply.json()


# ---------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------

_ENTRY = re.compile(
    r'<a href="(https://(?:drive|docs)\.google\.com/[^"]+)"[^>]*>.*?flip-entry-title">([^<]*)<',
    re.DOTALL,
)


def _public_folder(item: Item) -> list[Item]:
    reply = _get(f"https://drive.google.com/embeddedfolderview?id={item.id}"
                 + (f"&resourcekey={item.resource_key}" if item.resource_key else ""))
    with reply:
        page = b"".join(reply.iter_content(65536))[:5_000_000].decode("utf-8", "replace")
    if reply.status_code != 200 or "flip-" not in page:
        raise NotShared
    found = []
    for address, name in _ENTRY.findall(page):
        try:
            found.append(replace(parse_link(html.unescape(address)), name=html.unescape(name)))
        except DriveError:
            continue
    return found


def _private_folder(item: Item) -> list[Item]:
    session, found, page = _signed_in(), [], None
    _api(session, f"{API}/{item.id}", fields="id")  # an empty list would hide "not shared"
    while True:
        reply = _api(
            session, API, q=f"'{item.id}' in parents and trashed=false", pageSize=100,
            fields="nextPageToken, files(id,name,mimeType)", includeItemsFromAllDrives="true",
            **({"pageToken": page} if page else {}),
        )
        found += [Item(f["id"], _MIMES.get(f["mimeType"], "file"), f["name"])
                  for f in reply.get("files", [])]
        page = reply.get("nextPageToken")
        if not page:
            return found


def list_items(item: Item) -> list[tuple[Item, bool]]:
    """(file, private) for the file itself, or for everything in a folder."""
    if item.kind != "folder":
        return [(item, False)]
    found, waiting, seen = [], [item], set()
    while waiting:
        folder = waiting.pop(0)
        if folder.id in seen:
            continue
        seen.add(folder.id)
        private = False
        try:
            entries = _public_folder(folder)
        except NotShared:
            if not app_address():
                raise NotShared(_not_shared("folder")) from None
            private = True
            try:
                entries = _private_folder(folder)
            except NotShared:
                raise NotShared(_not_shared("folder")) from None
        waiting += [e for e in entries if e.kind == "folder"]
        found += [(e, private) for e in entries
                  if e.kind in _EXPORTS or Path(e.name).suffix.lower() in SUFFIXES]
        if len(found) > MAX_FOLDER_FILES or len(seen) > MAX_FOLDER_FILES:
            raise DriveError(f"This folder has more than {MAX_FOLDER_FILES} files. "
                             "Add its subfolders one by one.")
    if not found:
        raise DriveError("There are no files in this folder that the app can read.")
    return found


def _not_shared(what: str) -> str:
    address = app_address()
    return (
        f"The app can't open this {what}. In Google Drive choose Share, then General access: "
        "Anyone with the link"
        + (f". Or share it only with {address}" if address else "") + "."
    )


# ---------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------

def _get(address: str):
    """Open an address at Google. Never follows a redirect to anywhere else."""
    for _ in range(6):
        parts = urlsplit(address)
        host = parts.hostname or ""
        if parts.scheme != "https" or not (
            host.endswith(".google.com") or host.endswith(".googleusercontent.com")
        ):
            raise DriveError("Google sent an unexpected address.")
        reply = requests.get(address, stream=True, timeout=30, allow_redirects=False)
        if not reply.is_redirect:
            return reply
        address = urljoin(address, reply.headers["location"])
        reply.close()
    raise NotShared


def _file_name(header: str) -> str:
    match = re.search(r"filename\*=UTF-8''([^;]+)", header) or \
        re.search(r'filename="((?:[^"\\]|\\.)*)"', header)
    name = unquote(match.group(1)) if match else ""
    return " ".join(re.sub(r"[\x00-\x1f/\\]", " ", name).split())[:150]


def _open_public(item: Item):
    if item.kind in _EXPORTS:
        address = _EXPORTS[item.kind][0].format(id=item.id)
    else:
        address = ("https://drive.usercontent.google.com/download?export=download&confirm=t"
                   f"&id={item.id}")
    if item.resource_key:
        address += f"&resourcekey={item.resource_key}"
    reply = _get(address)
    header = reply.headers.get("content-disposition", "")
    if reply.status_code != 200 or not header:  # a page to sign in, or a quota notice
        reply.close()
        raise NotShared
    return _file_name(header.encode("latin-1", "replace").decode("utf-8", "replace")), reply


def _open_private(item: Item):
    session = _signed_in()
    about = _api(session, f"{API}/{item.id}", fields="name,mimeType")
    kind = _MIMES.get(about["mimeType"], "file")
    if kind in _EXPORTS:
        reply = session.get(f"{API}/{item.id}/export", params={"mimeType": _EXPORTS[kind][1]},
                            stream=True, timeout=60)
    else:
        reply = session.get(f"{API}/{item.id}", stream=True, timeout=60,
                            params={"alt": "media", "supportsAllDrives": "true"})
    if reply.status_code != 200:
        reply.close()
        raise NotShared
    return about["name"], reply


_one_at_a_time = threading.Semaphore(1)


@contextmanager
def downloaded(item: Item, on_progress=lambda _text: None):
    """The file on disk for a moment: yields (name, path, private)."""
    if not _one_at_a_time.acquire(timeout=120):
        raise DriveError("The app is reading another large file. Try again in a few minutes.")
    try:
        private = False
        try:
            name, reply = _open_public(item)
        except NotShared:
            if not app_address():
                raise NotShared(_not_shared("file")) from None
            private = True
            try:
                name, reply = _open_private(item)
            except NotShared:
                raise NotShared(_not_shared("file")) from None
        ending = _EXPORTS[item.kind][2] if item.kind in _EXPORTS else Path(name).suffix.lower()
        if ending not in SUFFIXES:
            reply.close()
            raise DriveError(f"{name or 'This file'}: this kind of file can't be read. Use PDF, "
                             "Word, Excel, text, or Google Docs, Sheets and Slides.")
        if not name.lower().endswith(ending):
            name += ending
        with reply, tempfile.TemporaryDirectory(prefix="docuask-") as folder:
            path = Path(folder) / f"file{ending}"
            _save(reply, path, name, on_progress)
            yield name, path, private
    except requests.RequestException as exc:
        raise DriveError(f"Google Drive did not answer ({type(exc).__name__}). "
                         "Try again in a moment.") from None
    finally:
        _one_at_a_time.release()


def _save(reply, path: Path, name: str, on_progress) -> None:
    most = MAX_PDF_BYTES if path.suffix == ".pdf" else MAX_OTHER_BYTES
    too_big = DriveError(f"{name} is larger than {most // 1_000_000} MB, the most the app reads "
                         f"for this kind of file.")
    if int(reply.headers.get("content-length") or 0) > most:
        raise too_big
    size, shown, deadline = 0, 0.0, time.monotonic() + MAX_SECONDS
    with path.open("wb") as file:
        for block in reply.iter_content(262_144):
            size += len(block)
            if size > most:
                raise too_big
            if time.monotonic() > deadline:
                raise DriveError(f"{name}: the download took too long.")
            file.write(block)
            if time.monotonic() - shown > 0.5:
                shown = time.monotonic()
                on_progress(f"Downloading {name}: {size / 1e6:.0f} MB")
