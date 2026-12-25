"""Optional SharePoint / Microsoft 365 folder ingestion via Microsoft Graph.

App-only auth (client credentials): register an Azure AD app, grant it the
Microsoft Graph *application* permission ``Sites.Read.All`` with admin
consent, and provide tenant/client id/secret via environment variables
(``SHAREPOINT_TENANT_ID``, ``SHAREPOINT_CLIENT_ID``,
``SHAREPOINT_CLIENT_SECRET``) or Streamlit secrets of the same names.
Everything here is stdlib urllib - no extra dependencies.

Two URL shapes are accepted (paste the folder's browser URL from the
document library, not a sharing link):
``https://<tenant>.sharepoint.com/sites/<site>/<library>/<folder>/...``
and the tenant-root variant without ``/sites/<site>``.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.parse
import urllib.request

GRAPH_BASE_URL = "https://graph.microsoft.com/v1.0"
TOKEN_URL_TEMPLATE = "https://login.microsoftonline.com/{tenant_id}/oauth2/v2.0/token"
ENV_TENANT_ID = "SHAREPOINT_TENANT_ID"
ENV_CLIENT_ID = "SHAREPOINT_CLIENT_ID"
ENV_CLIENT_SECRET = "SHAREPOINT_CLIENT_SECRET"
MAX_SHAREPOINT_FILE_BYTES = 25_000_000
NATIVE_SUFFIXES = {".pdf", ".docx", ".txt", ".csv", ".tsv", ".xlsx", ".png", ".jpg", ".jpeg", ".webp"}


def parse_sharepoint_folder_url(url: str) -> tuple[str, str, str, str]:
    """Return (hostname, site_path, library_name, folder_path)."""
    parsed = urllib.parse.urlparse((url or "").strip())
    hostname = (parsed.hostname or "").lower()
    if parsed.scheme not in ("http", "https") or not (
        hostname.endswith(".sharepoint.com") or hostname.endswith(".sharepoint.us")
    ):
        raise ValueError(
            "Expected a SharePoint folder URL like "
            "https://<tenant>.sharepoint.com/sites/<site>/<library>/<folder>."
        )
    segments = [
        urllib.parse.unquote(segment)
        for segment in parsed.path.split("/")
        if segment
    ]
    if segments and segments[0] in ("sites", "teams") and len(segments) >= 2:
        site_path = "/" + "/".join(segments[:2])
        library = segments[2] if len(segments) > 2 else ""
        folder_path = "/".join(segments[3:])
    else:
        site_path = ""
        library = segments[0] if segments else ""
        folder_path = "/".join(segments[1:])
    return hostname, site_path, library, folder_path


def build_client(tenant_id: str, client_id: str, client_secret: str) -> "GraphClient":
    missing = [
        name
        for name, value in (
            (ENV_TENANT_ID, tenant_id),
            (ENV_CLIENT_ID, client_id),
            (ENV_CLIENT_SECRET, client_secret),
        )
        if not (value or "").strip()
    ]
    if missing:
        raise ValueError(
            "SharePoint credentials are not configured - set environment "
            f"variables (or Streamlit secrets): {', '.join(missing)}. "
            "Register an Azure AD app with Microsoft Graph application "
            "permission Sites.Read.All and admin consent first."
        )
    return GraphClient(tenant_id.strip(), client_id.strip(), client_secret)


class GraphClient:
    """Minimal Microsoft Graph client (app-only token, JSON + downloads)."""

    def __init__(self, tenant_id: str, client_id: str, client_secret: str) -> None:
        self._tenant_id = tenant_id
        self._client_id = client_id
        self._client_secret = client_secret
        self._access_token: str | None = None

    def _get_token(self) -> str:
        if self._access_token:
            return self._access_token
        body = urllib.parse.urlencode(
            {
                "grant_type": "client_credentials",
                "client_id": self._client_id,
                "client_secret": self._client_secret,
                "scope": "https://graph.microsoft.com/.default",
            }
        ).encode()
        request = urllib.request.Request(
            TOKEN_URL_TEMPLATE.format(tenant_id=self._tenant_id),
            data=body,
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            method="POST",
        )
        payload = self._open_json(request)
        self._access_token = payload["access_token"]
        return self._access_token

    def _open_json(self, request: urllib.request.Request) -> dict:
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ValueError(f"Microsoft Graph request failed ({exc.code}): {detail}") from exc

    def get_json(self, path_or_url: str) -> dict:
        url = (
            path_or_url
            if path_or_url.startswith("http")
            else GRAPH_BASE_URL + path_or_url
        )
        request = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {self._get_token()}",
                "Accept": "application/json",
            },
        )
        return self._open_json(request)

    def get_bytes(self, url: str) -> bytes:
        """Download a pre-signed @microsoft.graph.downloadUrl (no auth header)."""
        with urllib.request.urlopen(url, timeout=60) as response:
            return response.read()

    def get_content_bytes(self, drive_id: str, item_id: str) -> bytes:
        """Authenticated /content fallback (redirects to a pre-signed URL)."""
        request = urllib.request.Request(
            f"{GRAPH_BASE_URL}/drives/{drive_id}/items/{item_id}/content",
            headers={"Authorization": f"Bearer {self._get_token()}"},
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            return response.read()


def resolve_folder(client, folder_url: str) -> tuple[str, str]:
    """Resolve a SharePoint folder URL to (drive_id, folder_item_id)."""
    hostname, site_path, library, folder_path = parse_sharepoint_folder_url(folder_url)
    site_lookup = (
        f"/sites/{hostname}:{urllib.parse.quote(site_path, safe='/')}"
        if site_path
        else f"/sites/{hostname}"
    )
    site = client.get_json(site_lookup)
    site_id = site["id"]

    drives = client.get_json(f"/sites/{site_id}/drives").get("value", [])
    drive = _select_drive(drives, library)
    drive_id = drive["id"]

    if folder_path:
        quoted = urllib.parse.quote(folder_path, safe="/")
        folder = client.get_json(f"/drives/{drive_id}/root:{quoted}")
    else:
        folder = client.get_json(f"/drives/{drive_id}/root")
    return drive_id, folder["id"]


def _select_drive(drives: list[dict], library: str) -> dict:
    if library:
        for drive in drives:
            if str(drive.get("name", "")).lower() == library.lower():
                return drive
    if len(drives) == 1:
        return drives[0]
    names = ", ".join(str(drive.get("name", "?")) for drive in drives) or "none"
    raise ValueError(
        f"Document library {library!r} was not found on this site. "
        f"Libraries available: {names}."
    )


def _list_children(client, drive_id: str, item_id: str) -> list[dict]:
    url: str | None = (
        f"/drives/{drive_id}/items/{item_id}/children?$top=200"
    )
    items: list[dict] = []
    while url:
        page = client.get_json(url)
        items.extend(page.get("value", []))
        url = page.get("@odata.nextLink")
    return items


def iter_folder_files(client, drive_id: str, folder_item_id: str):
    """Yield supported files under a folder, recursing into subfolders."""
    queue = [folder_item_id]
    visited: set[str] = set()
    while queue:
        current = queue.pop(0)
        if current in visited:
            continue
        visited.add(current)
        for entry in _list_children(client, drive_id, current):
            if "folder" in entry:
                queue.append(str(entry["id"]))
            elif "file" in entry and _target_name(entry) is not None:
                yield {
                    "id": entry["id"],
                    "name": entry.get("name", ""),
                    "size": entry.get("size"),
                    "downloadUrl": entry.get("@microsoft.graph.downloadUrl"),
                    "drive_id": drive_id,
                }


def _target_name(file_meta: dict) -> str | None:
    name = str(file_meta.get("name") or "")
    return name if name.lower().endswith(tuple(NATIVE_SUFFIXES)) else None


def fetch_file(client, file_meta: dict) -> tuple[str, bytes]:
    """Download one file as (indexing filename, bytes)."""
    name = _target_name(file_meta)
    if name is None:
        raise ValueError(f"Unsupported SharePoint file type: {file_meta.get('name')!r}")
    size = file_meta.get("size")
    if size is not None and int(size) > MAX_SHAREPOINT_FILE_BYTES:
        raise ValueError(
            f"Skipped {file_meta.get('name')!r}: "
            f"{int(size) / 1_000_000:.1f} MB exceeds the "
            f"{MAX_SHAREPOINT_FILE_BYTES // 1_000_000} MB SharePoint limit."
        )
    if file_meta.get("downloadUrl"):
        return name, client.get_bytes(str(file_meta["downloadUrl"]))
    return name, client.get_content_bytes(
        str(file_meta["drive_id"]), str(file_meta["id"])
    )
