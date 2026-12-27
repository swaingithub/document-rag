"""Documents that stay in Google Drive. Google is played by ``Google`` below."""

import io
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import app as app_module
import drive
import pdf
import storage
from helpers import account, as_user, button, field, files, labels, press, space, with_token
from retrieval import Chunk
from ui import _source_card

DATA = Path(__file__).parent / "data"
A, B, C = ("1" + letter * 32 for letter in "abc")


def link(drive_id=A, kind="file/d"):
    return f"https://drive.google.com/{kind}/{drive_id}/view?usp=sharing"


class Reply:
    def __init__(self, body=b"", status=200, **headers):
        self.status_code, self._body = status, io.BytesIO(body)
        self.headers = {k.replace("_", "-"): v for k, v in headers.items()}
        self.is_redirect = "location" in self.headers

    def iter_content(self, size):
        return iter(lambda: self._body.read(size), b"")

    def json(self):
        return json.loads(self._body.read())

    def raise_for_status(self):
        assert self.status_code < 400

    def close(self):
        pass

    __enter__ = lambda self: self
    __exit__ = lambda self, *_: None


@pytest.fixture
def google(monkeypatch):
    """``public`` and ``private`` files by id, as (name, bytes); ``folders`` as HTML."""
    world = SimpleNamespace(public={}, private={}, folders={}, asked=[], other=None)

    def get(address, **_kwargs):
        world.asked.append(address)
        if world.other:
            return world.other
        if "embeddedfolderview" in address:
            page = world.folders.get(address.split("id=")[1])
            return Reply(page.encode()) if page else Reply(b"sign in", 200)
        found = next((v for k, v in world.public.items() if k in address), None)
        if found is None:
            return Reply(b"<html>Sign in</html>", 200, content_type="text/html")
        return Reply(found[1], content_disposition=f'attachment; filename="{found[0]}"')

    class Session:
        def get(self, address, params=None, **_kwargs):
            found = next((v for k, v in world.private.items() if k in address), None)
            if found is None:
                return Reply(b"{}", 404)
            if (params or {}).get("alt") == "media":
                return Reply(found[1])
            return Reply(json.dumps({"name": found[0], "mimeType": "application/x"}).encode())

    monkeypatch.setattr(drive.requests, "get", get)
    monkeypatch.setattr(drive, "_signed_in", Session)
    monkeypatch.setattr(drive, "DEFAULT_CREDENTIALS_PATH", Path("none.json"))
    monkeypatch.delenv(drive.CREDENTIALS_JSON_VAR, raising=False)
    monkeypatch.delenv(drive.CREDENTIALS_ENV_VAR, raising=False)
    world.sign_in = lambda: monkeypatch.setenv(
        drive.CREDENTIALS_JSON_VAR, json.dumps({"client_email": "app@docuask.test"}))
    return world


# --- links -------------------------------------------------------------------

@pytest.mark.parametrize("address, kind", [
    (link(), "file"), (f"https://drive.google.com/open?id={A}", "file"),
    (f"https://drive.google.com/uc?export=download&id={A}", "file"),
    (f"https://drive.google.com/drive/u/2/folders/{A}?usp=sharing", "folder"),
    (f"https://docs.google.com/document/d/{A}/edit?tab=t.0", "document"),
    (f" https://docs.google.com/spreadsheets/d/{A}/edit#gid=0 ", "spreadsheets"),
    (f"https://docs.google.com/presentation/u/0/d/{A}/edit", "presentation"),
])
def test_links(address, kind):
    item = drive.parse_link(address)
    assert (item.id, item.kind) == (A, kind)
    assert drive.parse_link(item.url).id == A


@pytest.mark.parametrize("address", [
    "", "hello", link().replace("https", "http"), link().replace("google.com", "google.com.evil.test"),
    f"https://evil.test/file/d/{A}/view", "https://drive.google.com/drive/my-drive",
    f"https://docs.google.com/document/d/e/2PACX-{A}/pub", "https://drive.google.com/file/d/../x",
    f"https://user@evil.test/?https://drive.google.com/file/d/{A}",
])
def test_other_addresses_are_refused(address):
    with pytest.raises(drive.DriveError):
        drive.parse_link(address)


def test_never_leaves_google(google):
    for target in ("http://169.254.169.254/latest", "https://evil.test/x", "http://drive.google.com/x",
                   "https://notgoogle.com/", "https://google.com.evil.test/"):
        google.other = Reply(status=302, location=target)
        with pytest.raises(drive.DriveError, match="unexpected"):
            drive._get("https://drive.google.com/x")
    assert all("google.com/x" in address for address in google.asked)


# --- files -------------------------------------------------------------------

def read(item=None):
    with drive.downloaded(item or drive.parse_link(link())) as (name, path, private):
        return name, path.read_bytes(), private, path


def test_public_file_is_read_and_deleted(google):
    google.public[A] = ("notes.txt", b"hello")
    name, data, private, path = read()
    assert (name, data, private) == ("notes.txt", b"hello", False) and not path.parent.exists()


def test_google_docs_are_read_as_word(google):
    google.public[A] = ("Leave policy", b"x")
    assert read(drive.Item(A, "document"))[0] == "Leave policy.docx"
    assert "/export?format=docx" in google.asked[-1]


def test_problems_are_explained(google, monkeypatch):
    with pytest.raises(drive.NotShared, match="Anyone with the link[.]$"):
        read()
    google.sign_in()
    with pytest.raises(drive.NotShared, match="share it only with app@docuask.test"):
        read()
    google.public[A] = ("film.mp4", b"x")
    with pytest.raises(drive.DriveError, match="can't be read"):
        read()
    google.public[A] = ("big.txt", b"x" * 2000)
    monkeypatch.setattr(drive, "MAX_OTHER_BYTES", 1000)
    with pytest.raises(drive.DriveError, match="larger than"):
        read()  # Google didn't say how large it is
    google.other = Reply(b"x", content_length="5000", content_disposition='x; filename="big.txt"')
    with pytest.raises(drive.DriveError, match="larger than"):
        read()

    def offline(*_args, **_kwargs):
        raise drive.requests.ConnectionError
    monkeypatch.setattr(drive.requests, "get", offline)
    with pytest.raises(drive.DriveError, match="did not answer"):
        read()
    assert drive._one_at_a_time.acquire(blocking=False)  # given back every time
    drive._one_at_a_time.release()


def test_names_from_google():
    name = drive._file_name
    assert name("attachment; filename=\"a.pdf\"; filename*=UTF-8''%E0%A4%A8%E0%A4%BF.pdf") == "नि.pdf"
    assert name('attachment; filename="../../etc/passwd"') == ".. .. etc passwd"
    assert name("attachment") == ""


# --- folders -----------------------------------------------------------------

def entry(address, name):
    return f'<div class="flip-entry"><a href="{address}" target="_blank"><div>' \
           f'<div class="flip-entry-title">{name}</div></div></a></div>'


def test_public_folder_with_subfolder(google):
    google.folders[A] = entry(link(B), "one &amp; two.pdf") + entry(
        f"https://drive.google.com/drive/folders/{C}", "more") + entry(link(A), "film.mp4")
    google.folders[C] = entry(f"https://docs.google.com/document/d/{C}/edit", "Doc") + entry(
        f"https://drive.google.com/drive/folders/{A}", "back to the start")
    items = drive.list_items(drive.Item(A, "folder"))
    assert [(i.name, i.kind, p) for i, p in items] == [
        ("one & two.pdf", "file", False), ("Doc", "document", False)]


def test_folder_problems(google):
    with pytest.raises(drive.NotShared, match="this folder"):
        drive.list_items(drive.Item(A, "folder"))
    google.folders[A] = entry(link(B), "film.mp4")
    with pytest.raises(drive.DriveError, match="no files"):
        drive.list_items(drive.Item(A, "folder"))
    google.folders[A] = "".join(
        entry(link("1" + str(n).zfill(32)), f"{n}.pdf") for n in range(60))
    with pytest.raises(drive.DriveError, match="more than 50"):
        drive.list_items(drive.Item(A, "folder"))


# --- in the app --------------------------------------------------------------

@pytest.fixture
def team():
    for name in ("Ada", "Ed", "Vi"):
        account(name, "admin" if name == "Ada" else "member")
    ws, _token = space("ada")
    for name, role in (("Ed", "editor"), ("Vi", "viewer")):
        storage.accept_invite(storage.create_invite(ws, role, "Ada"), name)
    return ws


def add(app, *links):
    field(app.text_area, "Google Drive links, one per line").set_value("\n".join(links)).run()
    return press(app, "Add from Drive")


def texts(ws):
    return {c.filename: c.text for c in storage.library(storage.workspace(ws)).chunks}


def test_add_and_update(google, team):
    google.public[A] = ("policy.txt", b"Leave is 20 days")
    app = add(as_user("Ed", team), link())
    assert not app.exception and texts(team)["policy.txt"] == "Leave is 20 days"
    source = storage.file_sources(team)["policy.txt"]
    assert source["drive"] == A and source["link"].endswith(f"/file/d/{A}/view")
    assert "Update policy\\.txt" in labels(app) and "Update guide\\.txt" not in labels(app)

    google.public[A] = ("policy.txt", b"Leave is 25 days")
    press(app, "Update policy\\.txt")
    assert not app.exception and texts(team)["policy.txt"] == "Leave is 25 days"
    press(app, "Update policy\\.txt")  # nothing changed
    assert not app.error and len(files(team)) == 2

    del google.public[A]
    press(app, "Update policy\\.txt")
    assert "can't open this file" in app.error[0].value
    assert texts(team)["policy.txt"] == "Leave is 25 days"  # the old text stays


def test_only_editors(google, team):
    google.public[A] = ("policy.txt", b"text")
    add(as_user("Ed", team), link())
    app = as_user("Vi", team)
    assert not [b for b in app.button if b.label.startswith(("Update", "Add from"))]


def test_other_files_with_the_same_name_are_kept(google, team):
    google.public.update({A: ("guide.txt", b"first"), B: ("guide.txt", b"second")})
    add(as_user("Ed", team), link(A), link(B), link(A))
    assert texts(team) == {"guide.txt": "json dumps converts python objects",
                           "guide (2).txt": "first", "guide (3).txt": "second"}


def test_one_bad_link_does_not_stop_the_others(google, team):
    google.public[B] = ("good.txt", b"good")
    storage.set_page_limit(team, 2)
    google.public[C] = ("late.txt", b"late")
    app = add(as_user("Ed", team), "nonsense", link(A), link(B), link(C))
    assert files(team) == ["good.txt", "guide.txt"]
    shown = " ".join(e.value for e in app.error).replace("\\", "")
    assert "not a Google Drive link" in shown and "can't open this file" in shown
    assert "late.txt: not added" in shown


def test_private_file_belongs_to_who_added_it(google, team):
    google.sign_in()
    google.private[A] = ("salaries.txt", b"private text")
    add(as_user("Ada", team), link())
    assert texts(team)["salaries.txt"] == "private text"
    press(as_user("Ed", team), "Update salaries\\.txt")  # may update it where it already is
    other, _ = space("ed", name="Eds own")
    app = add(as_user("Ed", other), link())
    assert files(other) == ["guide.txt"] and "added to the app by someone else" in app.error[0].value
    mine, _ = space("ada", name="Adas other")
    add(as_user("Ada", mine), link())
    assert "salaries.txt" in files(mine)


def test_rights_lost_while_downloading(google, team, monkeypatch):
    google.public[A] = ("policy.txt", b"text")
    real = drive._save

    def slow(*args):
        real(*args)
        storage.set_member(team, "ed", "viewer", "Ada")

    monkeypatch.setattr(drive, "_save", slow)
    add(as_user("Ed", team), link())
    assert files(team) == ["guide.txt"]


def test_works_without_accounts(google):
    ws, token = space()
    google.public[A] = ("h.pdf", (DATA / "hindi.pdf").read_bytes())
    app = add(with_token(ws, token), link())
    assert not app.exception and len(storage.library(storage.workspace(ws)).chunks) == 11
    assert button(app, "Update h\\.pdf")


# --- reading and showing -----------------------------------------------------

def test_large_pdf_page_by_page(monkeypatch, tmp_path):
    source = tmp_path / "h.pdf"
    source.write_bytes((DATA / "hindi.pdf").read_bytes())
    monkeypatch.setattr(pdf, "PAGES_AT_ONCE", 3)
    seen = []
    pages = pdf._read_large(source, lambda n, of: seen.append((n, of)))
    assert pages == pdf.read_pdf(source.read_bytes()) == pdf.read_pdf_apart(source)
    assert seen == [(n, 10) for n in range(1, 11)]
    monkeypatch.setattr(pdf, "MAX_PAGES", 5)
    with pytest.raises(ValueError, match="at most 5"):
        pdf._read_large(source, lambda *_: None)


def test_scanned_or_broken_pdf(tmp_path):
    from pypdf import PdfWriter

    writer = PdfWriter()
    writer.add_blank_page(100, 100)
    writer.write(tmp_path / "scan.pdf")
    with pytest.raises(ValueError, match="only pictures"):
        app_module._drive_pages("scan.pdf", tmp_path / "scan.pdf", lambda _t: None)
    (tmp_path / "bad.pdf").write_bytes(b"%PDF-1.7 broken")
    with pytest.raises(ValueError):
        pdf.read_pdf_apart(tmp_path / "bad.pdf")


def test_open_original_is_a_safe_link():
    card = _source_card(Chunk("t", "a.pdf", 1, url=f"https://drive.google.com/file/d/{A}/view"), frozenset(), True)
    assert ">Open original</a>" in card and 'rel="noopener noreferrer"' in card
    assert "<a " not in _source_card(Chunk("t", "a", 1, url="javascript:alert(1)"), frozenset(), True)
    assert '"><script' not in _source_card(Chunk("t", "a", 1, url='https://x"><script>'), frozenset(), True)
