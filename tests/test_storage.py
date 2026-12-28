"""The database: nothing lost, nothing readable without the key, nothing kept too long."""

import json
import os
import stat
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

import storage
from auth import User
from retrieval import Chunk
from storage import StorageError

ROOT = Path(__file__).resolve().parents[1]


def make(name="Team", owner="ada"):
    workspace_id, _token = storage.create_workspace(name, owner)
    return workspace_id


def add(ws, *texts, name="a.txt", by="ada", **kwargs):
    return storage.add_files(
        ws, [(name, [Chunk(t, name, i) for i, t in enumerate(texts, 1)])], by, **kwargs)


def docs(ws):
    return storage.library(storage.workspace(ws)).chunks


def ask(ws, chat, text, **kwargs):
    return storage.add_message(ws, chat, {"role": "user", "content": text}, **kwargs)


def answer(ws, chat, question, text="answer", **extra):
    return storage.add_message(
        ws, chat, {"role": "assistant", "content": text, **extra}, question=question)


def said(ws, chat="c"):
    return [m["content"] for m in storage.messages(ws, chat)]


# --- tokens ------------------------------------------------------------------

def test_tokens():
    token = storage.generate_workspace_token()
    grouped = "-".join(token[i : i + 5] for i in range(0, 20, 5)).upper()
    assert storage.normalize_workspace_token(f" {grouped} ") == token
    assert storage.hash_token(grouped) == storage.hash_token(token) != token
    for wrong in ("too-short", "z" * 20, "../../etc/passwd"):
        with pytest.raises(ValueError, match="Invalid workspace token"):
            storage.hash_token(wrong)


def test_open_by_token_and_replace_it():
    ws, token = storage.create_workspace("Sales  team ")
    assert storage.find_by_token(token).name == "Sales team"
    new = storage.replace_token(ws, "ada")
    assert storage.find_by_token(token) is None
    assert storage.find_by_token(new).token == new


# --- documents ---------------------------------------------------------------

def test_documents_round_trip():
    ws = make()
    chunk = Chunk("text", "doc.pdf", 2, 1, url="http://example.com", section="Intro")
    storage.add_files(ws, [("doc.pdf", [chunk])], "ada")
    assert docs(ws) == [chunk]
    assert [c.text for c, _ in storage.library(storage.workspace(ws)).index.search("text")]


def test_new_version_replaces_the_old_only_when_asked():
    ws = make()
    add(ws, "20 days", name="policy.txt")
    add(ws, "other", name="other.txt")
    assert add(ws, "25 days", name="policy.txt", replace=["policy.txt"]) == (1, ["policy.txt"], {})
    assert add(ws, "25 days", name="policy.txt", replace=["policy.txt"]) == (0, [], {})
    assert add(ws, "another office", name="policy.txt") == (1, [], {})
    assert sorted(c.text for c in docs(ws)) == ["25 days", "another office", "other"]


def test_two_files_with_one_name_in_one_upload_are_both_kept():
    ws = make()
    storage.add_files(ws, [("r.txt", [Chunk("North", "r.txt", 1)]),
                           ("r.txt", [Chunk("South", "r.txt", 1)])], "ada", replace=["r.txt"])
    assert [c.text for c in docs(ws)] == ["North", "South"]


def test_web_pages_are_not_added_twice():
    ws = make()
    page = Chunk("text", "Title", 1, url="http://e.com/a")
    assert storage.add_passages(ws, [page, page], "ada") == (1, {})
    assert storage.add_passages(ws, [page], "ada") == (0, {})


def test_documents_are_kept_in_memory_once_and_refreshed():
    ws = make()
    add(ws, "one")
    before = storage.workspace(ws)
    assert storage.library(before) is storage.library(storage.workspace(ws))
    ask(ws, "c", "a chat does not reload the documents")
    assert storage.library(storage.workspace(ws)) is storage.library(before)
    storage.remove_file(ws, "a.txt", "ada")
    assert docs(ws) == []


def test_vectors():
    ws = make()
    add(ws, "one", "two")
    ids = storage.passages_to_embed(ws, "m")
    assert [t for _i, t in ids] == ["one", "two"]
    storage.save_vectors(ws, "m", {i: [float(n), 0.5] for n, (i, _t) in enumerate(ids)})
    found = storage.library(storage.workspace(ws))
    assert found.embeddings.tolist() == [[0, 0.5], [1, 0.5]]
    add(ws, "three", name="b.txt")
    assert storage.library(storage.workspace(ws)).embeddings is None
    assert [t for _i, t in storage.passages_to_embed(ws, "m")] == ["three"]
    assert len(storage.passages_to_embed(ws, "other")) == 3
    storage.save_vectors(ws, "other", {})
    assert len(storage.passages_to_embed(ws, "other")) == 3  # the old model's are gone


# --- chats -------------------------------------------------------------------

def test_answers_stay_under_their_question():
    ws = make()
    first, second = ask(ws, "c", "one?"), ask(ws, "c", "two?")
    answer(ws, "c", second, "two")
    answer(ws, "c", first, "one", sources=[(Chunk("s", "a.txt", 1), 0.5)], note="n", by="x")
    assert said(ws) == ["one?", "one", "two?", "two"]
    message = storage.messages(ws, "c")[1]
    assert message["sources"] == [(Chunk("s", "a.txt", 1), 0.5)] and message["note"] == "n"


def test_signal_tells_what_to_redraw():
    ws = make()
    ask(ws, "mine", "question")

    def changed(action):
        before = storage.signal(ws, "mine")
        action()
        return [a != b for a, b in zip(before, storage.signal(ws, "mine"))]

    documents_or_settings, my_chat, list_only = (
        [True, False, False], [False, True, False], [False, False, True])
    assert changed(lambda: add(ws, "text")) == documents_or_settings
    assert changed(lambda: storage.rename_workspace(ws, "New", "ada")) == documents_or_settings
    assert changed(lambda: ask(ws, "mine", "more")) == my_chat
    assert changed(lambda: ask(ws, "theirs", "new chat")) == list_only
    assert changed(lambda: ask(ws, "theirs", "their chat goes on")) == [False] * 3
    assert changed(lambda: storage.delete_chat(ws, "theirs", "ada")) == list_only
    assert changed(lambda: storage.delete_chat(ws, "mine", "ada")) == [False, True, True]
    storage.delete_workspace(ws)
    assert storage.signal(ws, "mine") is None


def test_chat_list_and_deleting():
    ws = make()
    question = ask(ws, "a", "  first\n question ", creator="ada")
    ask(ws, "b", "x" * 80)
    assert [(c.id, c.title, c.creator) for c in storage.chats(ws)] == [
        ("b", "x" * 47 + "...", ""), ("a", "first question", "ada")]
    storage.delete_chat(ws, "a", "ada")
    assert answer(ws, "a", question) is None  # deleted while the answer was written
    assert [c.id for c in storage.chats(ws)] == ["b"]


def test_retry_only_removes_a_failed_turn():
    ws = make()
    good, bad, open_ = ask(ws, "c", "good?"), ask(ws, "c", "bad?"), ask(ws, "c", "open?")
    right = answer(ws, "c", good)
    failed = answer(ws, "c", bad, is_error=True)
    assert storage.drop_failed_turn(ws, "c", right) == ""
    assert storage.drop_failed_turn(ws, "c", failed) == "bad?"
    assert storage.drop_failed_turn(ws, "c", failed) == ""  # someone else was faster
    assert storage.drop_failed_turn(ws, "c", open_) == "open?"
    assert said(ws) == ["good?", "answer"]


# --- people ------------------------------------------------------------------

def test_invitation_makes_the_account_and_runs_out():
    ws = make()
    storage.save_account(User("ada", "hash", "member"), new=True)
    code = storage.create_invite(ws, "editor", "ada", uses=1)
    invite = storage.find_invite(code)
    assert (invite.name, invite.role, invite.by, invite.uses_left) == ("Team", "editor", "ada", 1)
    assert storage.accept_invite(code, "Ben", User("Ben", "hash", "viewer")) == ws
    assert storage.role_of(ws, "ben") == "editor" and storage.accounts()["ben"].role == "member"
    assert storage.find_invite(code) is None
    with pytest.raises(StorageError, match="Ask for a new one"):
        storage.accept_invite(code, "Cy", User("Cy", "hash", "viewer"))
    assert set(storage.accounts()) == {"ada", "ben"}  # no account without a valid invitation


def test_invitation_never_lowers_a_role_or_takes_a_name():
    ws = make()
    code = storage.create_invite(ws, "viewer", "ada", uses=10)
    storage.accept_invite(code, "ada")
    assert storage.role_of(ws, "ada") == "owner"
    assert storage.find_invite(code).uses_left == 10
    storage.accept_invite(code, "Ben", User("Ben", "hash", "viewer"))
    with pytest.raises(StorageError, match="taken"):
        storage.accept_invite(code, "BEN", User("BEN", "other", "viewer"))
    assert storage.accounts()["ben"].password_hash == "hash"
    storage.cancel_invite(ws, storage.invites(ws)[0].id, "ada")
    assert storage.find_invite(code) is None


def test_invitations_expire(clock):
    ws = make()
    code = storage.create_invite(ws, "viewer", "ada")
    clock.days = storage.INVITE_DAYS + 0.1
    assert storage.find_invite(code) is None and storage.invites(ws) == []


def test_a_workspace_always_has_an_owner():
    ws = make()
    for role in ("editor", None):
        with pytest.raises(StorageError, match="needs an owner"):
            storage.set_member(ws, "ada", role, "ada")
    code = storage.create_invite(ws, "owner", "ada")
    storage.accept_invite(code, "ben")
    storage.set_member(ws, "ada", None, "ben")
    assert storage.members(ws) == [("ben", "owner")]
    assert storage.my_workspaces("ada") == [] and storage.my_workspaces("BEN")[0][1] == "Team"


def test_only_a_workspace_without_owner_can_be_claimed():
    ws = make(owner="")
    storage.claim(ws, "ben", as_owner=False)
    assert storage.role_of(ws, "ben") == "editor"
    storage.claim(ws, "ada", as_owner=True)
    storage.claim(ws, "ben", as_owner=True)
    assert storage.members(ws) == [("ada", "owner"), ("ben", "editor")]


def test_deleting_a_workspace_takes_everything_with_it():
    ws = make()
    add(ws, "text")
    ask(ws, "c", "question")
    storage.create_invite(ws, "viewer", "ada")
    storage.delete_workspace(ws)
    with storage._reading() as db:
        for table in ("workspaces", "members", "invites", "files", "passages", "chats",
                      "messages", "events"):
            assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0, table
    for change in (lambda: add(ws, "late"), lambda: ask(ws, "c", "late")):
        with pytest.raises(storage.Gone):
            change()


# --- clearing ----------------------------------------------------------------

def test_new_workspaces_clear_after_thirty_hours(clock):
    ws = make()
    add(ws, "secret text")
    ask(ws, "old", "old question")
    clock.days = 20 / 24
    ask(ws, "new", "new question")
    clock.days = 29.9 / 24
    storage.purge()
    assert len(storage.chats(ws)) == 2 and docs(ws)
    clock.days = 30.1 / 24
    storage.purge()
    assert [c.id for c in storage.chats(ws)] == ["new"] and docs(ws) == []
    assert "Cleared automatically: 1 chat and 1 file" in storage.events(ws)[0][2]
    assert not any("a.txt" in text for _at, _by, text in storage.events(ws))
    assert storage.role_of(ws, "ada") == "owner"  # the workspace itself stays


def test_use_keeps_documents(clock):
    ws = make()
    add(ws, "text")
    clock.days = 20 / 24
    storage.touch(storage.workspace(ws))
    clock.days = 45 / 24
    storage.purge()
    assert docs(ws)


def test_never_means_never_and_timers_can_change(clock):
    ws = make()
    add(ws, "text")
    ask(ws, "c", "question")
    storage.set_timers(ws, None, None, "ada")
    clock.days = 4000
    storage.purge()
    assert docs(ws) and storage.chats(ws)
    assert storage.workspace(ws).docs_clear_at is None
    assert storage.chats_to_clear(ws, 7) == 1 and storage.chats_to_clear(ws, None) == 0
    storage.set_timers(ws, 7, None, "ada")
    storage.purge(every=0)
    assert storage.chats(ws) == [] and docs(ws)


def test_other_workspaces_are_left_alone(clock):
    ws, other = make(), make("Other")
    for each in (ws, other):
        add(each, "text")
        ask(each, "c", "question")
    storage.set_timers(other, None, None, "ada")
    clock.days = 31
    storage.purge()
    assert not docs(ws) and docs(other) and storage.chats(other)


# --- secrecy -----------------------------------------------------------------

def files_on_disk():
    return b"".join(p.read_bytes() for p in Path("rag_stores").rglob("*") if p.is_file())


def test_nothing_readable_on_disk():
    ws, token = storage.create_workspace("Hidden name", "ada")
    storage.add_files(ws, [("hiddenfile.txt", [Chunk("hidden passage", "hiddenfile.txt", 1)])], "ada")
    answer(ws, "c", ask(ws, "c", "hidden question"), "hidden answer")
    code = storage.create_invite(ws, "viewer", "ada")
    disk = files_on_disk()
    for secret in ("idden", token, code):
        assert secret.encode() not in disk
    for path in (storage.DATA_DIR / "docuask.db", storage.KEY_PATH):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_deleted_data_leaves_the_disk(monkeypatch):
    # Look for the encrypted bytes themselves.
    ws = make()
    add(ws, "text")
    ask(ws, "c", "question")
    with storage._reading() as db:
        blobs = [db.execute("SELECT data FROM passages").fetchone()[0],
                 db.execute("SELECT data FROM messages").fetchone()[0]]
    assert all(blob in files_on_disk() for blob in blobs)
    storage.clear_workspace(ws, "ada")
    assert not any(blob in files_on_disk() for blob in blobs)


def test_wrong_or_missing_key(monkeypatch):
    ws = make()
    storage._stores.clear()
    monkeypatch.setenv("DATA_KEY", storage.new_data_key())
    with pytest.raises(StorageError, match="not the key"):
        storage.workspace(ws)
    monkeypatch.setenv("DATA_KEY", "nonsense")
    with pytest.raises(StorageError, match="not a valid key"):
        storage.workspace(ws)
    monkeypatch.delenv("DATA_KEY")
    assert storage.workspace(ws).name == "Team"
    storage._stores.clear()
    monkeypatch.setenv("REQUIRE_LOGIN", "1")  # a server: never make up a key
    with pytest.raises(StorageError, match="not set on the server"):
        storage.workspace(ws)


def test_text_cannot_be_moved_to_another_workspace():
    ws, other = make(), make("Other")
    add(ws, "text")
    with storage._writing() as db:
        db.execute("UPDATE files SET workspace = ?", (other,))
    with pytest.raises(Exception):
        docs(other)


# --- many at once ------------------------------------------------------------

def test_many_people_at_once_lose_nothing():
    ws = make()
    problems = []

    def person(n):
        try:
            for i in range(5):
                add(ws, f"text {n}-{i}", name=f"file-{n}-{i}.txt")
                answer(ws, f"chat-{n % 3}", ask(ws, f"chat-{n % 3}", f"question {n}-{i}"))
        except Exception as exc:
            problems.append(exc)

    people = [threading.Thread(target=person, args=(n,)) for n in range(12)]
    [p.start() for p in people]
    [p.join() for p in people]
    assert problems == []
    assert len(docs(ws)) == 60 and len(storage.events(ws)) == 61
    turns = [m for c in range(3) for m in storage.messages(ws, f"chat-{c}")]
    assert len(turns) == 120
    assert [m["role"] for m in turns] == ["user", "assistant"] * 60


def test_two_copies_of_the_app_share_one_database(tmp_path):
    ws = make()
    code = ("import sys, storage\n"
            "for i in range(25):\n"
            f"    storage.add_message({ws!r}, 'c', {{'role': 'user', 'content': sys.argv[1] + str(i)}})\n")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    running = [subprocess.Popen([sys.executable, "-c", code, n], cwd=tmp_path, env=env) for n in "abc"]
    assert [p.wait(30) for p in running] == [0, 0, 0]
    assert len(set(said(ws))) == 75


# --- files from earlier versions ---------------------------------------------

def old_file(token, **extra):
    chunk = {"text": "Leave is 20 days", "filename": "policy.pdf", "page": 3, "chunk_id": 1}
    source = {"chunk": chunk, "score": 0.5}
    path = Path("rag_stores") / f"rag_store_{storage.hash_token(token)}.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps({
        "version": 1, "theme": "Light", "chunks": [chunk, {**chunk, "text": "Two", "chunk_id": 2}],
        "messages": [{"role": "user", "content": "How long?", "ts": "10:00"},
                     {"role": "assistant", "content": "20 days", "ts": "10:01", "sources": [source]}],
        **extra,
    }))
    return path


def test_old_files_are_imported_and_never_clear(clock):
    token = storage.generate_workspace_token()
    path = old_file(token, embedding_model="m", embedded_chunks=2, chat_id="b",
                    chat_updated="2026-01-02T10:00:00",
                    chats=[{"id": "a", "updated": "", "messages": [{"role": "user", "content": "Older"}]}])
    np.save(path.with_suffix(".embeddings.npy"), np.array([[1, 0], [0, 1]], dtype=np.float32))
    clock.days = 400
    storage.purge()
    space = storage.find_by_token(token)
    assert (space.chat_days, space.doc_days, space.theme, space.token) == (None, None, "Light", "")
    found = storage.library(space)
    assert [(c.text, c.page) for c in found.chunks] == [("Leave is 20 days", 3), ("Two", 3)]
    assert found.embeddings.tolist() == [[1, 0], [0, 1]] and space.embedding_model == "m"
    assert {c.title for c in storage.chats(space.id)} == {"How long?", "Older"}
    question, reply = storage.messages(space.id, "b")
    assert reply["sources"][0][0].filename == "policy.pdf" and question["ts"] == "10:00"
    assert not path.exists()
    assert sorted(p.name for p in Path("rag_stores/old").iterdir()) == sorted(
        [path.name, path.with_suffix(".embeddings.npy").name])


def test_broken_old_file_is_left_alone():
    good, bad = storage.generate_workspace_token(), storage.generate_workspace_token()
    old_file(good)
    path = old_file(bad)
    path.write_text("{not json")
    assert storage.find_by_token(good) and storage.find_by_token(bad) is None
    assert path.read_text() == "{not json"


# --- sessions, backup, old copies ---------------------------------------------

def test_sessions_end(clock):
    token = storage.start_session("Ada", "proof", 14 * storage.DAY)
    assert storage.find_session(token) == ("ada", "proof")
    assert storage.find_session("") is None and storage.find_session("other") is None
    assert token.encode() not in files_on_disk()
    clock.days = 14.1
    assert storage.find_session(token) is None
    storage.purge()
    with storage._reading() as db:
        assert db.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 0
    token = storage.start_session("Ada", "proof", 60)
    storage.end_session(token)
    assert storage.find_session(token) is None


def test_backup_and_restore(clock):
    ws = make()
    add(ws, "before")
    answer(ws, "c", ask(ws, "c", "question?"))
    saved = storage.backup()
    assert b"question?" not in saved
    storage.remove_file(ws, "a.txt", "ada")
    storage.delete_chat(ws, "c", "ada")
    other = make("Made later")
    before = storage.signal(ws, "c")
    clock.days = 40  # documents would be past their time

    assert storage.restore(saved) == 1
    kept = Path("rag_stores/before-restore.db")
    assert stat.S_IMODE(kept.stat().st_mode) == 0o600
    earlier = kept.read_bytes()
    os.utime(kept, (storage.now(), storage.now()))
    storage.purge(every=0)
    assert kept.exists()
    assert [c.text for c in docs(ws)] == ["before"]
    assert storage.workspace(other) is None
    assert storage.chats(ws) == []  # a chat past its time doesn't come back
    assert storage.signal(ws, "c") != before
    assert storage.restore(earlier) == 2 and storage.workspace(other)
    assert sorted(p.name for p in Path("rag_stores").iterdir()
                  if not p.name.startswith("docuask.db")) == ["before-restore.db"]
    clock.days = 60
    storage.purge(every=0)
    assert not kept.exists()


def test_restore_refuses_other_files(monkeypatch):
    ws = make()
    add(ws, "text")
    saved = storage.backup()
    other = sqlite_file()
    for wrong in (b"", b"not a database", other, saved[:5000]):
        with pytest.raises(StorageError):
            storage.restore(wrong)
    monkeypatch.setattr(storage, "_data_key", lambda: b"k" * 32)
    Path("rag_stores").rename("mine")
    storage._stores.clear()
    make("With another key")
    with pytest.raises(StorageError, match="another DATA_KEY"):
        storage.restore(saved)
    assert not list(Path("rag_stores").glob("*.tmp*"))


def sqlite_file():
    import sqlite3

    with sqlite3.connect("other.db") as db:
        db.execute("CREATE TABLE cats (name TEXT)")
    db.close()
    return Path("other.db").read_bytes()


def test_backup_while_people_work():
    ws = make()
    stop = threading.Event()
    problems = []

    def work():
        n = 0
        while not stop.is_set():
            try:
                ask(ws, "c", f"question {n}")
                n += 1
            except Exception as exc:
                problems.append(exc)

    person = threading.Thread(target=work)
    person.start()
    copies = [storage.backup() for _ in range(5)]
    stop.set()
    person.join()
    assert problems == [] and storage.restore(copies[-1]) == 1


def test_old_copies_are_deleted_only_on_request():
    token = storage.generate_workspace_token()
    old_file(token)
    ws = storage.find_by_token(token).id
    Path("rag_stores/old/note.txt").write_text("mine")
    assert len(storage.old_copies()) == 1
    assert storage.delete_old_copies() == 1 and storage.old_copies() == []
    assert Path("rag_stores/old/note.txt").exists()  # not ours to delete
    assert len(docs(ws)) == 2


# --- how full the server is --------------------------------------------------

def test_page_limit_refuses_whole_files():
    ws = make()
    read = [(name, [Chunk(f"{name} {n}", name, n) for n in range(pages)])
            for name, pages in (("big", 6), ("small", 4), ("one", 1))]
    assert storage.add_files(ws, read, "ada", limit=5) == (5, [], {"big": 6})
    assert {c.filename for c in docs(ws)} == {"small", "one"}
    assert add(ws, "more", name="late", limit=5) == (0, [], {"late": 1})
    web = [Chunk(f"page {n}", "site", n, url="http://e.com") for n in range(3)]
    assert storage.add_passages(ws, web, "ada", limit=6) == (0, {"site": 3})
    assert storage.add_passages(ws, web, "ada", limit=8) == (3, {})


def test_replacing_counts_the_room_of_the_old_version():
    ws = make()
    add(ws, "1", "2", "3", name="a.txt")
    assert add(ws, "4", "5", "6", "7", name="a.txt", replace=["a.txt"], limit=4) == (
        4, ["a.txt"], {})
    assert add(ws, *"abcde", name="a.txt", replace=["a.txt"], limit=4) == (0, [], {"a.txt": 5})
    assert [c.text for c in docs(ws)] == ["4", "5", "6", "7"]  # the old version stays


def test_two_people_cannot_pass_the_limit_together():
    ws = make()
    results = []
    people = [threading.Thread(target=lambda n=n: results.append(
        add(ws, *[f"{n}-{i}" for i in range(4)], name=f"{n}.txt", limit=10))) for n in range(8)]
    [p.start() for p in people]
    [p.join() for p in people]
    assert len(docs(ws)) == 8 and sorted(r[0] for r in results) == [0] * 6 + [4, 4]


def test_a_full_server_keeps_what_it_has(monkeypatch):
    ws = make()
    add(ws, "kept")
    with storage._reading() as db:
        used = storage._used_bytes(db)
    monkeypatch.setenv("STORAGE_LIMIT_MB", str((used + 50_000) * 3 / 1e6))
    with pytest.raises(storage.Full):
        add(ws, *[os.urandom(1000).hex() for _ in range(100)], name="huge.txt")
    assert [c.text for c in docs(ws)] == ["kept"]
    assert not any("huge" in text for _a, _b, text in storage.events(ws))
    ask(ws, "c", "questions still work")
    add(ws, "small", name="b.txt")


def test_disk_full_is_explained(monkeypatch):
    ws = make()

    def fail(*_args):
        raise storage.sqlite3.OperationalError("database or disk is full")

    with monkeypatch.context() as patch:
        patch.setattr(storage, "_add_passages", fail)
        with pytest.raises(storage.Full, match="storage is full"):
            add(ws, "text")
    assert docs(ws) == []
    add(ws, "works again")


def test_deleted_space_is_free_again():
    ws = make()
    add(ws, *[os.urandom(1000).hex() for _ in range(300)], name="huge.txt")
    full = storage.usage().used
    storage.remove_file(ws, "huge.txt", "ada")
    assert storage.usage().used < full / 3


def test_usage_and_warnings(monkeypatch, tmp_path):
    monkeypatch.setenv("STORAGE_LIMIT_MB", "500")
    assert storage.capacity() == pytest.approx(500e6 / 3)
    monkeypatch.setattr(storage, "CGROUP", tmp_path / "none")
    assert storage.memory() is None and storage.usage().warning == ""
    group = tmp_path / "group"
    group.mkdir()
    (group / "memory.max").write_text("512000000\n")
    (group / "memory.stat").write_text("anon 400000000\nfile 90000000\n")
    monkeypatch.setattr(storage, "CGROUP", group)
    assert storage.memory() == (400e6, 512e6) and "Memory is 78% full" in storage.usage().warning
    (group / "memory.max").write_text("max\n")
    assert storage.memory() is None
    assert "Storage is 70% full" in storage.Usage(70, 100, None).warning
    assert storage.Usage(69, 100, None).warning == ""


def test_limits_and_largest():
    big, small = make("Big"), make("Small", "ben")
    add(big, "1", "2", "3")
    add(small, "1")
    assert storage.page_limit(big) == storage.PAGE_LIMIT == 5000
    storage.set_default_page_limit(500)
    storage.set_page_limit(big, 9000)
    assert (storage.page_limit(big), storage.page_limit(small)) == (9000, 500)
    assert [(s.workspace, s.owner, s.pages, s.limit) for s in storage.largest_workspaces()] == [
        (big, "ada", 3, 9000), (small, "ben", 1, 500)]
    storage.set_page_limit(big, None)
    assert storage.page_limit(big) == 500


def test_idle_workspaces_leave_memory(monkeypatch):
    spaces = [make(str(n)) for n in range(4)]
    for ws in spaces:
        add(ws, *[f"some words about topic {n}" for n in range(50)])
        docs(ws)
    size = storage._libraries[spaces[-1]][1].size
    assert size > 50 * 500 and len(storage._libraries) == 4
    monkeypatch.setattr(storage, "LIBRARY_MEMORY", size * 2.5)
    add(spaces[0], "changed", name="new.txt")
    docs(spaces[0])
    assert list(storage._libraries) == [spaces[3], spaces[0]]  # the most recently used
    monkeypatch.setattr(storage, "LIBRARY_MEMORY", 1)
    docs(spaces[1])
    assert list(storage._libraries) == [spaces[1]]  # never the one in use
