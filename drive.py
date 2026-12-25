"""Optional Google Drive folder ingestion (read-only, service account).

The google-api-python-client / google-auth imports are lazy, so the core
app runs without them (see requirements-drive.txt). A service-account
credentials JSON is used so a self-hosted Streamlit server needs no
per-user OAuth consent flow: share the Drive folder with the service
account's email (read-only) and sync by folder ID.

Google-native files are exported to a supported format (Docs -> TXT,
Sheets -> CSV, Slides/Drawings -> PDF); native files are filtered to the
suffixes extract_pages() understands. Unsupported types are skipped.
"""

from __future__ import annotations

import io
import os
from pathlib import Path

FOLDER_MIME = "application/vnd.google.folder"
DRIVE_READONLY_SCOPE = "https://www.googleapis.com/auth/drive.readonly"
MAX_DRIVE_FILE_BYTES = 25_000_000
DEFAULT_CREDENTIALS_PATH = (
    Path(__file__).parent / ".streamlit" / "drive-credentials.json"
)
CREDENTIALS_ENV_VAR = "GOOGLE_SERVICE_ACCOUNT_FILE"

EXPORT_MIMES: dict[str, tuple[str, str]] = {
    "application/vnd.google-apps.document": ("text/plain", ".txt"),
    "application/vnd.google-apps.spreadsheet": ("text/csv", ".csv"),
    "application/vnd.google-apps.presentation": ("application/pdf", ".pdf"),
    "application/vnd.google-apps.drawing": ("application/pdf", ".pdf"),
}
NATIVE_SUFFIXES = {".pdf", ".docx", ".txt", ".csv", ".tsv", ".xlsx", ".png", ".jpg", ".jpeg", ".webp"}


def target_name(file_meta: dict) -> str | None:
    """Filename to index this Drive file as, or None if unsupported."""
    name = str(file_meta.get("name") or "")
    mime = str(file_meta.get("mimeType") or "")
    if mime in EXPORT_MIMES:
        return Path(name).stem + EXPORT_MIMES[mime][1] if name else None
    return name if Path(name).suffix.lower() in NATIVE_SUFFIXES else None


def build_service(credentials_path: str | Path | None = None):
    """Build a Drive v3 service from a service-account JSON file."""
    path = Path(
        credentials_path
        or os.environ.get(CREDENTIALS_ENV_VAR)
        or DEFAULT_CREDENTIALS_PATH
    )
    if not path.exists():
        raise ValueError(
            f"Drive credentials file not found: {path}. Create a service "
            f"account key, save it there (or set {CREDENTIALS_ENV_VAR}), "
            "and share the folder with the service account email."
        )
    try:
        from google.oauth2.service_account import Credentials
        from googleapiclient.discovery import build
    except ImportError as exc:
        raise ValueError(
            "Google Drive support is not installed - "
            "pip install -r requirements-drive.txt"
        ) from exc
    credentials = Credentials.from_service_account_file(
        str(path), scopes=[DRIVE_READONLY_SCOPE]
    )
    return build("drive", "v3", credentials=credentials, cache_discovery=False)


def _read_media(request) -> bytes:
    from googleapiclient.http import MediaIoBaseDownload

    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _status, done = downloader.next_chunk()
    return buffer.getvalue()


def _list_children(service, folder_id: str) -> list[dict]:
    files: list[dict] = []
    page_token = None
    while True:
        response = (
            service.files()
            .list(
                q=f"'{folder_id}' in parents and trashed=false",
                spaces="drive",
                fields="nextPageToken, files(id,name,mimeType,size,modifiedTime)",
                pageSize=100,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                corpora="allDrives",
            )
            .execute()
        )
        files.extend(response.get("files", []))
        page_token = response.get("nextPageToken")
        if not page_token:
            return files


def iter_folder_files(service, folder_id: str):
    """Yield supported files under a folder, recursing into subfolders."""
    queue = [folder_id]
    visited: set[str] = set()
    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        for entry in _list_children(service, current):
            if entry.get("mimeType") == FOLDER_MIME:
                queue.append(str(entry["id"]))
            elif target_name(entry) is not None:
                yield entry


def fetch_file(service, file_meta: dict) -> tuple[str, bytes]:
    """Download one file as (indexing filename, bytes)."""
    name = target_name(file_meta)
    if name is None:
        raise ValueError(f"Unsupported Drive file type: {file_meta.get('name')!r}")
    size = file_meta.get("size")
    if size is not None and int(size) > MAX_DRIVE_FILE_BYTES:
        raise ValueError(
            f"Skipped {file_meta.get('name')!r}: "
            f"{int(size) / 1_000_000:.1f} MB exceeds the "
            f"{MAX_DRIVE_FILE_BYTES // 1_000_000} MB Drive limit."
        )
    mime = str(file_meta.get("mimeType") or "")
    if mime in EXPORT_MIMES:
        request = service.files().export(
            fileId=file_meta["id"], mimeType=EXPORT_MIMES[mime][0]
        )
    else:
        request = service.files().get_media(fileId=file_meta["id"])
    return name, _read_media(request)
