import pytest

import drive


class FakeRequest:
    def __init__(self, data):
        self.data = data

    def execute(self):
        return self.data


class FakeService:
    """Minimal Drive API stand-in: files().list/export/get_media."""

    def __init__(self, tree, contents=None, exports=None):
        self._tree = tree
        self._contents = contents or {}
        self._exports = exports or {}
        self.list_queries = []

    def files(self):
        return self

    def list(self, q=None, pageToken=None, **_kwargs):
        self.list_queries.append(q)
        folder_id = q.split("'")[1]
        return FakeRequest({"files": self._tree.get(folder_id, [])})

    def get_media(self, fileId=None):
        return FakeRequest(self._contents[fileId])

    def export(self, fileId=None, mimeType=None):
        return FakeRequest(self._exports[(fileId, mimeType)])


@pytest.fixture(autouse=True)
def fake_media_reader(monkeypatch):
    monkeypatch.setattr(drive, "_read_media", lambda request: request.data)


def _service():
    tree = {
        "root": [
            {"id": "pdf1", "name": "handbook.pdf", "mimeType": "application/pdf"},
            {"id": "sheet1", "name": "Budget 2026", "mimeType": "application/vnd.google-apps.spreadsheet"},
            {"id": "sub", "name": "Archive", "mimeType": "application/vnd.google.folder"},
            {"id": "vid1", "name": "clip.mp4", "mimeType": "video/mp4"},
        ],
        "sub": [
            {"id": "doc1", "name": "Policy", "mimeType": "application/vnd.google-apps.document"},
        ],
    }
    exports = {
        ("sheet1", "text/csv"): b"Name,Amount\nAlice,500\n",
        ("doc1", "text/plain"): b"Leave allowance is 25 days.",
    }
    contents = {"pdf1": b"%PDF-fake-bytes"}
    return FakeService(tree, contents, exports)


def test_target_name_exports_and_native():
    assert drive.target_name({"name": "Budget 2026", "mimeType": "application/vnd.google-apps.spreadsheet"}) == "Budget 2026.csv"
    assert drive.target_name({"name": "Policy", "mimeType": "application/vnd.google-apps.document"}) == "Policy.txt"
    assert drive.target_name({"name": "slides", "mimeType": "application/vnd.google-apps.presentation"}) == "slides.pdf"
    assert drive.target_name({"name": "handbook.pdf", "mimeType": "application/pdf"}) == "handbook.pdf"
    assert drive.target_name({"name": "clip.mp4", "mimeType": "video/mp4"}) is None


def test_iter_folder_files_recurses_and_skips_unsupported():
    service = _service()
    names = [entry["name"] for entry in drive.iter_folder_files(service, "root")]
    assert names == ["handbook.pdf", "Budget 2026", "Policy"]


def test_fetch_file_native_and_exported():
    service = _service()
    by_id = {
        entry["id"]: entry
        for entry in drive.iter_folder_files(service, "root")
    }
    name, data = drive.fetch_file(service, by_id["pdf1"])
    assert (name, data) == ("handbook.pdf", b"%PDF-fake-bytes")

    name, data = drive.fetch_file(service, by_id["sheet1"])
    assert name == "Budget 2026.csv"
    assert data == b"Name,Amount\nAlice,500\n"


def test_fetch_file_rejects_oversized_and_unsupported():
    service = _service()
    big = {"id": "big", "name": "huge.pdf", "mimeType": "application/pdf", "size": str(drive.MAX_DRIVE_FILE_BYTES + 1)}
    with pytest.raises(ValueError, match="exceeds the"):
        drive.fetch_file(service, big)
    with pytest.raises(ValueError, match="Unsupported"):
        drive.fetch_file(service, {"id": "v", "name": "clip.mp4", "mimeType": "video/mp4"})


def test_build_service_without_credentials_file(tmp_path):
    with pytest.raises(ValueError, match="credentials file not found"):
        drive.build_service(tmp_path / "missing.json")
