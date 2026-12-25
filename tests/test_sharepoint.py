import io
import urllib.request

import pytest

import sharepoint


def test_parse_sharepoint_folder_url():
    hostname, site, library, folder = sharepoint.parse_sharepoint_folder_url(
        "https://contoso.sharepoint.com/sites/team/Shared%20Documents/Reports%202026/Q1"
    )
    assert (hostname, site, library, folder) == (
        "contoso.sharepoint.com",
        "/sites/team",
        "Shared Documents",
        "Reports 2026/Q1",
    )

    hostname, site, library, folder = sharepoint.parse_sharepoint_folder_url(
        "https://contoso.sharepoint.com/Documents/Policies"
    )
    assert (site, library, folder) == ("", "Documents", "Policies")

    with pytest.raises(ValueError, match="SharePoint folder URL"):
        sharepoint.parse_sharepoint_folder_url("https://example.com/sites/team/Documents")
    with pytest.raises(ValueError, match="SharePoint folder URL"):
        sharepoint.parse_sharepoint_folder_url("not a url")


def test_build_client_requires_all_credentials():
    with pytest.raises(ValueError, match="SHAREPOINT_TENANT_ID"):
        sharepoint.build_client("", "client", "secret")
    with pytest.raises(ValueError, match="SHAREPOINT_CLIENT_SECRET"):
        sharepoint.build_client("tenant", "client", "")


class FakeGraphClient:
    """Canned Graph responses keyed by the paths sharepoint.py requests."""

    def __init__(self):
        self.requested = []
        self.downloaded = []
        self.content_fetched = []

    def get_json(self, path):
        self.requested.append(path)
        if path.startswith("/sites/contoso.sharepoint.com:"):
            return {"id": "site-1"}
        if path == "/sites/site-1/drives":
            return {"value": [
                {"id": "drive-1", "name": "Shared Documents"},
                {"id": "drive-2", "name": "Other Library"},
            ]}
        if path == "/drives/drive-1/root:Reports%202026":
            return {"id": "folder-1"}
        if path == "/drives/drive-1/items/folder-1/children?$top=200":
            return {
                "value": [
                    {"id": "f1", "name": "handbook.pdf", "size": 100, "file": {},
                     "@microsoft.graph.downloadUrl": "https://download/f1"},
                    {"id": "sub", "name": "Archive", "folder": {}},
                ],
                "@odata.nextLink": "page-2",
            }
        if path == "page-2":
            return {"value": [
                {"id": "f2", "name": "clip.mp4", "size": 10, "file": {},
                 "@microsoft.graph.downloadUrl": "https://download/f2"},
            ]}
        if path == "/drives/drive-1/items/sub/children?$top=200":
            return {"value": [
                {"id": "f3", "name": "notes.txt", "size": 50, "file": {}},
            ]}
        raise AssertionError(f"unexpected Graph path: {path}")

    def get_bytes(self, url):
        self.downloaded.append(url)
        return b"bytes-from:" + url.encode()

    def get_content_bytes(self, drive_id, item_id):
        self.content_fetched.append((drive_id, item_id))
        return b"content-bytes"


def test_resolve_folder_picks_library_and_subfolder():
    client = FakeGraphClient()
    drive_id, item_id = sharepoint.resolve_folder(
        client,
        "https://contoso.sharepoint.com/sites/team/Shared Documents/Reports 2026",
    )
    assert (drive_id, item_id) == ("drive-1", "folder-1")


def test_iter_and_fetch_files_with_pagination():
    client = FakeGraphClient()
    entries = list(sharepoint.iter_folder_files(client, "drive-1", "folder-1"))
    assert [entry["name"] for entry in entries] == ["handbook.pdf", "notes.txt"]

    name, data = sharepoint.fetch_file(client, entries[0])
    assert (name, data) == ("handbook.pdf", b"bytes-from:https://download/f1")

    # No downloadUrl -> authenticated /content fallback.
    name, data = sharepoint.fetch_file(client, entries[1])
    assert (name, data) == ("notes.txt", b"content-bytes")
    assert client.content_fetched == [("drive-1", "f3")]


def test_fetch_rejects_oversized():
    client = FakeGraphClient()
    big = {"id": "big", "name": "huge.pdf", "size": sharepoint.MAX_SHAREPOINT_FILE_BYTES + 1,
           "downloadUrl": "https://download/big", "drive_id": "drive-1"}
    with pytest.raises(ValueError, match="exceeds the"):
        sharepoint.fetch_file(client, big)


class _FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_graph_client_token_flow_and_error_wrapping(monkeypatch):
    seen = []

    def fake_urlopen(request, timeout=None):
        seen.append(request)
        if "oauth2/v2.0/token" in request.full_url:
            return _FakeResponse(b'{"access_token": "tok-123"}')
        if request.get_header("Authorization") == "Bearer tok-123":
            return _FakeResponse(b'{"id": "site-1"}')
        raise AssertionError("missing bearer token")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = sharepoint.GraphClient("tenant-1", "client-1", "secret-1")
    assert client.get_json("/sites/contoso.sharepoint.com") == {"id": "site-1"}
    # Token is fetched once and cached for subsequent calls.
    assert client.get_json("/sites/contoso.sharepoint.com") == {"id": "site-1"}
    assert len(seen) == 3
    assert b"grant_type=client_credentials" in seen[0].data


def test_graph_client_wraps_http_errors(monkeypatch):
    import urllib.error

    def failing_urlopen(request, timeout=None):
        raise urllib.error.HTTPError(
            request.full_url, 403, "Forbidden", hdrs=None, fp=io.BytesIO(b'{"error":"denied"}')
        )

    monkeypatch.setattr(urllib.request, "urlopen", failing_urlopen)
    client = sharepoint.GraphClient("tenant-1", "client-1", "secret-1")
    with pytest.raises(ValueError, match="403.*denied"):
        client.get_json("/sites/contoso.sharepoint.com")
