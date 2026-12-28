"""Starting without an account: in memory, and saved in the visitor's browser."""

import io
import json
import sqlite3
import zipfile

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

import auth
import here
import sharing
import storage
from helpers import (
    PASSWORD, account, add_file, as_user, files, labels, press, sign_in, space,
    use_local_model, visit,
)
from test_guests import make_account, notes, open_address
from retrieval import Chunk

SECRET = "the merger with Blue Whale closes in May"


@pytest.fixture
def team(monkeypatch):
    account("Ada", "admin")
    monkeypatch.setattr(here, "available", True)
    yield
    for ws in list(storage._here):
        storage._close_here(ws)


@pytest.fixture
def news(monkeypatch):
    """What the browser answers, by task, and what it was asked."""
    said, asked = {}, []

    def ask(task, workspace_id="", code="", version=""):
        asked.append((task, workspace_id))
        return said.pop(task, {})
    monkeypatch.setattr(here, "ask_browser", ask)
    return said, asked


def start():
    app = visit()
    press(app, "Start without an account")
    assert not app.exception
    return app, app.session_state["workspace_id"]


def copy_of(ws):
    return storage.sealed_copy(storage.here_copy(ws)[0])[0]


def on_disk():
    return b"".join(p.read_bytes() for p in storage.DATA_DIR.rglob("*") if p.is_file())


def main_count(table):
    with sqlite3.connect(storage.DATA_DIR / "docuask.db") as db:
        return db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


# --- on the screen -----------------------------------------------------------

def test_start_add_and_ask_without_an_account(team, answers):
    app, ws = start()
    assert "here" in app.query_params and "w" not in app.query_params
    assert "Saved only in this browser" in notes(app) + "".join(c.value for c in app.caption)
    add_file(ws, "plan.txt", SECRET)
    use_local_model(app.run())
    press(app, "Summarize the documents")
    assert not app.exception and app.main.chat_message
    assert "Guest" not in "".join(m.value for m in app.markdown)
    assert {"Share", "Save online", "Delete my data"} <= labels(app)
    assert not labels(app) & {"Settings", "Add from Drive", "Sync SharePoint folder"}
    for table in ("workspaces", "files", "passages", "chats", "messages", "events", "limits"):
        assert main_count(table) == 0
    assert ws.encode() not in on_disk()


def test_only_the_memory_limits_the_pages(team, monkeypatch):
    import app as module
    ws, _token = storage.start_here()
    here_visit = sharing.Visit(space=storage.workspace(ws), accounts=True)
    assert module.page_limit(here_visit) is None
    big = [("big.txt", [Chunk(f"page {i}", "big.txt", i) for i in range(6000)])]
    assert storage.add_files(ws, big, "", limit=None)[0] == 6000
    monkeypatch.setattr(storage, "memory", lambda: (300e6, 524e6))  # 182 MB are free
    add_file(ws, "small.txt", "text")
    monkeypatch.setattr(storage, "memory", lambda: (400e6, 524e6))
    with pytest.raises(storage.Full, match="no room for this many pages"):
        add_file(ws, "more.txt", "text")
    assert files(ws) == ["big.txt", "small.txt"]
    storage.move_to_account(ws, "ada", storage.SignUp(pages=100))
    assert storage.page_limit(ws) == 6001  # what they have stays


# --- adding files ------------------------------------------------------------

def test_reading_what_the_browser_sent(team):
    import app as module
    ws, other = "a" * 16, "b" * 16
    here._codes["code"] = (ws, float("inf"))
    pages = ["First page about the merger with Blue Whale.", "", "The third page has more words."]
    ok = here.keep_file("code", "book.pdf", "text", json.dumps(pages).encode())
    raw = here.keep_file("code", "notes.txt", "file", b"plain notes")
    scan = here.keep_file("code", "scan.pdf", "text", json.dumps(["", " "]).encode())
    odd = here.keep_file("code", "odd.pdf", "text", b"not json")
    theirs = here.keep_file("code", "x.txt", "file", b"x")
    assert here.take_file(theirs, other) is None
    read, errors = module.read_picked([
        {"name": "book.pdf", "ticket": ok}, {"name": "notes.txt", "ticket": raw},
        {"name": "scan.pdf", "ticket": scan}, {"name": "odd.pdf", "ticket": odd},
        {"name": "again.pdf", "ticket": ok}, {"name": "locked.pdf", "error": "is locked"},
    ], ws)
    assert [name for name, _c in read] == ["book.pdf", "notes.txt"]
    assert [(c.page, c.text) for c in read[0][1]][0] == (1, pages[0])
    assert [c.page for c in read[0][1]] == [1, 2, 3]
    bad = here.keep_file("code", "bad.pdf", "file", b"%PDF-1.4 nonsense")
    assert "damaged" in module.read_picked([{"name": "bad.pdf", "ticket": bad}], ws)[1][0]
    assert len(errors) == 4 and "no extractable text" in errors[0]
    assert "not received" in errors[2] and errors[3] == "locked.pdf: is locked"


def test_picked_files_are_added_and_replaced(team, news, monkeypatch):
    app, ws = start()
    sent = []
    monkeypatch.setattr(here, "pick_files", lambda *_: sent.pop() if sent else [])
    here._codes["code"] = (ws, float("inf"))
    for text in ("old text", "new text"):
        sent.append([{"name": "plan.txt",
                      "ticket": here.keep_file("code", "plan.txt", "file", text.encode())}])
        app.run()
        assert not app.exception
    assert [c.text for c in storage.library(storage.workspace(ws)).chunks] == ["new text"]


def test_packed_files_larger_than_the_memory(monkeypatch):
    packed = io.BytesIO()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as inside:
        inside.writestr("sheet.xml", b"0" * 51 * 2**20)
    here.check_unzipped("bomb.xlsx", packed.getvalue())
    monkeypatch.setattr(storage, "memory", lambda: (300e6, 524e6))
    with pytest.raises(ValueError, match="no room"):
        here.check_unzipped("bomb.xlsx", packed.getvalue())
    here.check_unzipped("broken.xlsx", b"not a zip")


def test_the_reader_for_the_browser():
    import gzip
    for name in ("pdf.mjs", "pdf.worker.mjs"):
        body, headers = here.pdf_file(name)
        assert here.PDFJS.encode() in gzip.decompress(body)
        assert headers["Content-Type"].startswith("text/javascript")
    assert here.pdf_file("../storage.py") is None


def test_coming_back_with_the_copy(team, news):
    said, _asked = news
    app, ws = start()
    add_file(ws, "plan.txt", SECRET)
    blob = copy_of(ws)
    storage._close_here(ws)  # everyone left
    app = open_address(here="1")
    assert "Opening your documents" in notes(app) and not app.chat_input
    said["open"] = {"kind": "open", "ticket": here.take_in(blob)}
    app.run()
    assert not app.exception and app.chat_input and files(ws) == ["plan.txt"]


def test_an_open_window_comes_back_by_itself(team, news):
    said, _asked = news
    app, ws = start()
    add_file(ws, "plan.txt", SECRET)
    blob = copy_of(ws)
    storage._close_here(ws)  # for example after a new version was started
    app.run()
    assert "Opening your documents" in notes(app)
    said["open"] = {"kind": "open", "ticket": here.take_in(blob)}
    assert app.run().chat_input


def test_nothing_or_something_wrong_in_the_browser(team, news):
    said, _asked = news
    for answer, words in (
        ({"kind": "none"}, "no longer has your documents"),
        ({"kind": "failed", "text": ""}, "couldn't be opened"),
        ({"kind": "failed", "text": "in an account now"}, "in an account now"),
        ({"kind": "open", "ticket": "made up"}, "couldn't be opened"),
    ):
        app = open_address(here="1")
        said["open"] = answer
        app.run()
        assert not app.exception and words in notes(app) and "Open workspace" in labels(app)


def test_start_page_finds_what_the_cookie_forgot(team, news):
    said, _asked = news
    said["look"] = {"kind": "found"}
    app = visit()
    assert "Continue with your documents" in labels(app)
    assert "Start without an account" not in labels(app)


def test_safari_is_warned(team, monkeypatch):
    ws, _token = storage.start_here()
    for browser, warned in (("Version/18 Safari/605", True), ("Chrome/140 Safari/537", False)):
        monkeypatch.setattr(sharing.st, "context", type("C", (), {"headers": {"User-Agent": browser}}))
        assert ("7 days" in sharing.clearing_note(storage.workspace(ws))) == warned


def test_delete_my_data(team, news):
    said, asked = news
    app, ws = start()
    press(app, "Delete my data")
    next(b for b in app.button if b.key == "confirm_action").click().run()
    assert storage.workspace(ws) is None and ("forget", ws) in asked
    assert "Start without an account" in labels(app) and "were deleted" in notes(app)
    said["forget"] = {"kind": "gone", "left": 0}
    app.run()
    asked.clear()
    app.run()
    assert ("forget", ws) not in asked


def test_share_moves_it_into_a_new_account(team, news, answers):
    _said, asked = news
    app, ws = start()
    add_file(ws, "plan.txt", SECRET)
    use_local_model(app.run())
    press(app, "Summarize the documents")
    said_before = storage.messages(ws, storage.chats(ws)[0].id)
    press(app, "Share")
    make_account(app, "Nina")
    assert not app.exception and ws in app.query_params["w"]
    assert ws not in storage._here and storage.role_of(ws, "nina") == "owner"
    assert files(ws) == ["plan.txt"] and storage.page_limit(ws) == 1000
    after = storage.messages(ws, storage.chats(ws)[0].id)
    assert [m["content"] for m in after] == [m["content"] for m in said_before]
    assert storage.workspace(ws).doc_days == 1.25
    assert ("forget", ws) in asked and app.main.chat_message
    press(app, "Share")
    assert any("guest=" in c.value for c in app.code)


def test_an_account_that_is_full_keeps_the_copy(team, news):
    storage.sign_up(auth.User("Nina", auth.hash_password(PASSWORD, iterations=1000)))
    storage.create_workspace("One", "nina", storage.sign_up_rules())
    app, ws = start()
    press(app, "Share")
    sign_in(app, "nina")
    assert "can have 1 workspace" in notes(app) and ws in storage._here
    with pytest.raises(storage.StorageError, match="1 workspace"):
        storage.move_to_account(ws, "nina", storage.sign_up_rules())
    assert main_count("workspaces") == 1 and ws in storage._here


def test_only_where_it_can_work(team, monkeypatch):
    monkeypatch.setattr(here, "available", False)
    assert "Start without an account" not in labels(visit())
    monkeypatch.setattr(here, "available", True)
    assert "Start without an account" in labels(visit())
    assert "Start without an account" not in labels(as_user("Ada"))
    storage.save_sign_up_rules(storage.SignUp(trying=False))
    assert "Start without an account" not in labels(visit())
    with pytest.raises(storage.StorageError):
        storage.start_here()


def test_no_accounts_no_change(monkeypatch):
    monkeypatch.setattr(here, "available", True)
    assert "Start without an account" not in labels(visit())


def test_questions_with_the_team_key_are_counted_together(team):
    import app as module
    import privacy
    ws, _token = storage.start_here()
    other, _token = storage.start_here()
    policy = privacy.load_policy(True)
    who = {module._team_member(sharing.Visit(space=storage.workspace(w), accounts=True))
           for w in (ws, other)}
    assert who == {sharing.TRYING}
    assert module._daily(sharing.Visit(space=storage.workspace(ws), accounts=True), policy) == 100


# --- the copy ----------------------------------------------------------------

def test_copy_is_sealed(team):
    ws, token = storage.start_here()
    add_file(ws, "plan.txt", SECRET)
    blob = copy_of(ws)
    for part in (b"Blue Whale", b"plan.txt", token.encode(), b"SQLite"):
        assert part not in blob
    storage._close_here(ws)
    for wrong in (b"", b"x" * 500, blob[:-1] + bytes([blob[-1] ^ 1])):
        with pytest.raises(storage.StorageError, match="can't be opened"):
            storage.open_copy(wrong)
    assert storage.open_copy(blob) == (ws, token) and files(ws) == ["plan.txt"]


def test_old_copy_never_replaces_a_newer_open_one(team):
    ws, _token = storage.start_here()
    old = copy_of(ws)
    add_file(ws, "plan.txt", SECRET)
    storage.open_copy(old)
    assert files(ws) == ["plan.txt"]


def test_copy_is_useless_after_moving(team):
    ws, _token = storage.start_here()
    blob = copy_of(ws)
    storage.move_to_account(ws, "ada", None)
    with pytest.raises(storage.Moved):
        storage.open_copy(blob)
    assert storage.page_limit(ws) == storage.PAGE_LIMIT


def test_everything_moves(team):
    ws, _token = storage.start_here()
    account("Ed")
    other, _ = space("ada", messages=[{"role": "user", "content": "theirs"}])  # takes the ids
    storage.add_files(ws, [
        (name, [Chunk(f"{name} page {i} " + "same words " * 40, name, i) for i in range(30)])
        for name in ("a.txt", "b.txt")], "", sources={"a.txt": {"link": "https://example.com"}})
    storage.save_vectors(ws, "model", {p: [0.5, i] for i, (p, _t) in enumerate(
        storage.passages_to_embed(ws, "model"))})
    q = storage.add_message(ws, "c", {"role": "user", "content": "one?"})
    storage.add_message(ws, "c", {"role": "assistant", "content": "1"}, question=q, mark="m")
    q = storage.add_message(ws, "c", {"role": "user", "content": "two?"})
    before = storage._load_library(ws)[1]
    storage.move_to_account(ws, "Ed", None)
    after = storage._load_library(ws)[1]
    assert [c.text for c in after.chunks] == [c.text for c in before.chunks]
    assert (after.embeddings == before.embeddings).all()
    assert storage.file_sources(ws) == {"a.txt": {"link": "https://example.com"}}
    assert [m["content"] for m in storage.messages(ws, "c")] == ["one?", "1", "two?"]
    assert storage.saved_answer(ws, "m")["content"] == "1"
    assert storage.drop_failed_turn(ws, "c", storage.messages(ws, "c")[2]["id"]) == "two?"
    assert files(other) == ["guide.txt"] and storage.my_workspaces("ed")[0][0] == ws


def test_memory_is_given_back(team, monkeypatch):
    ws, _token = storage.start_here()
    storage._here[ws].seen -= storage.HERE_MINUTES * 60 + 1
    storage.close_forgotten()
    assert ws not in storage._here and storage.workspace(ws) is None
    with pytest.raises(storage.Gone):
        add_file(ws, "late.txt", "text")
    monkeypatch.setattr(storage, "memory", lambda: (480.0e6, 524e6))
    with pytest.raises(storage.StorageError, match="Many people"):
        storage.start_here()


# --- the addresses -----------------------------------------------------------

def test_addresses(team):
    import server
    client = TestClient(Starlette(routes=[
        Route("/here", server.here_open, methods=["POST"]),
        Route("/here/{code}", server.here_copy)]))
    mine = {"X-DocuAsk": "1"}
    ws, token = storage.start_here()
    code, version = storage.here_copy(ws)
    reply = client.get(f"/here/{code}", headers=mine)
    assert reply.headers["X-Version"] == version and reply.headers["Cache-Control"] == "no-store"
    assert client.get(f"/here/{code}").status_code == 404  # as another site would
    assert client.get("/here/wrong", headers=mine).status_code == 404
    assert client.post("/here", content=reply.content).status_code == 403
    ticket = client.post("/here", content=reply.content, headers=mine).json()["ticket"]
    assert here.redeem(ticket) == (ws, token) and here.redeem(ticket) is None
    answer = client.post("/here", content=b"made up", headers=mine).json()
    assert "can't be opened" in answer["error"] and not answer["moved"]
    storage.move_to_account(ws, "ada", None)
    assert client.post("/here", content=reply.content, headers=mine).json()["moved"]


def test_address_for_files(team, monkeypatch):
    import server
    client = TestClient(Starlette(routes=[
        Route("/here", server.here_open, methods=["POST"]),
        Route("/here/file/{code}", server.here_file, methods=["POST"])]))
    here._codes["good"] = ("w", float("inf"))
    here._codes["old"] = ("w", 0.0)
    mine = {"X-DocuAsk": "1", "X-Name": "..%2F%E0%A4%95.pdf", "X-Kind": "text"}
    ticket = client.post("/here/file/good", content=b"[]", headers=mine).json()["ticket"]
    assert here._files[ticket][1] == "\u0915.pdf" and here.take_file(ticket, "w") == ("text", b"[]")
    for code, headers in (("old", mine), ("bad", mine), ("good", {**mine, "X-DocuAsk": "0"}),
                          ("good", {**mine, "X-Kind": "other"})):
        assert client.post(f"/here/file/{code}", content=b"x", headers=headers).status_code == 403
    monkeypatch.setattr(storage, "memory", lambda: (400e6, 524e6))  # 82 MB are free
    text = client.post("/here/file/good", content=b"x" * 5_000_000, headers=mine).json()
    raw = client.post("/here/file/good", content=b"x" * 5_000_000,
                      headers={**mine, "X-Kind": "file"}).json()
    assert "ticket" in text and "no room" in raw["error"]
    full = client.post("/here", content=b"x" * 30_000_000, headers=mine).json()
    assert "still in this browser" in full["error"]
