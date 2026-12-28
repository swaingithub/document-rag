"""Less space, and not a letter lost."""

import json
import random

import pytest

import storage
from packing import ENOUGH, FileZip, ZippedChunk, squash, unsquash
from retrieval import Chunk
from test_storage import add, docs, files_on_disk, make

WORDS = ("the employee may carry over unused days of paid leave until march unless the manager "
         "agrees in writing invoice payment within notice period वेतन अवकाश ଛୁଟି ଦିନ").split()


def prose(number, count=350):
    pick = random.Random(number)
    return " ".join(pick.choice(WORDS) + str(pick.randrange(9)) for _ in range(count))


ODD = ["", " ", "a", "\x00\x01{", "{\"text\": 1}", "line\r\nbreak\t", "नमस्ते दुनिया", "ଓଡ଼ିଆ ଭାଷା",
       "😀" * 50, "x" * 100_000, "\ud7ff\ue000", "1,25,000.00 ₹", prose(1)]


@pytest.mark.parametrize("text", ODD)
def test_every_text_comes_back_exactly(text):
    for words in (b"", prose(2).encode()):
        assert unsquash(squash(text.encode(), words), words).decode() == text
        chunk = Chunk(text, "a.pdf", 3, 1, "https://x.test", "Leave")
        zipped = ZippedChunk(chunk, words, {})
        assert zipped.text == text and zipped == chunk and chunk == zipped
    assert ZippedChunk(chunk, b"", {}) != Chunk(text + "!", "a.pdf", 3, 1, "https://x.test", "Leave")


def test_a_file_is_read_in_its_order_with_old_passages_among_them():
    values = [{"text": t, "page": n} for n, t in enumerate([*ODD, *map(prose, range(60))])]
    writer, blobs = FileZip(), []
    for number, value in enumerate(values):
        if number % 7 == 3:  # as an earlier version saved it
            blobs.append(json.dumps(value, ensure_ascii=False).encode())
            writer.unpack(blobs[-1])
        else:
            blobs.append(writer.pack(value))
    assert writer.full and len(b"".join(blobs[-9:])) < 9 * len(json.dumps(values[-1])) / 2
    reader = FileZip()
    assert [reader.unpack(blob) for blob in blobs] == values


def test_added_in_parts_and_by_several_files():
    ws, texts = make(), [prose(n) for n in range(90)]
    for start in range(0, 90, 13):
        add(ws, *texts[:start + 13], name="big.txt")  # only the new ones are added
        add(ws, *ODD[2:], str(start), name=f"{start}.txt")
    storage._libraries.clear()
    assert [c.text for c in docs(ws) if c.filename == "big.txt"] == texts
    assert [c.text for c in docs(ws) if c.filename == "13.txt"] == [*ODD[2:], "13"]
    assert docs(ws)[0].filename is docs(ws)[1].filename  # kept once
    found = storage.library(storage.workspace(ws)).index.search("₹ 1,25,000.00")
    assert found and "1,25,000.00" in found[0][0].text


def test_a_file_never_depends_on_another_one():
    """Deleting a file must take all of its words away, and hurt no other file."""
    ws = make()
    add(ws, *[prose(n) for n in range(30)], name="secret.txt")
    add(ws, *[prose(n) for n in range(30)], name="same.txt")
    with storage._reading() as db:
        blobs = [r[0] for r in db.execute(
            "SELECT data FROM passages WHERE file = (SELECT MIN(id) FROM files)")]
    storage.remove_file(ws, "secret.txt", "ada")
    storage._libraries.clear()
    assert [c.text for c in docs(ws)] == [prose(n) for n in range(30)]
    assert not any(blob in files_on_disk() for blob in blobs)


def save_like_before(ws):
    """Turn the database back into one from an earlier version."""
    store = storage._store()
    with storage._writing() as db:
        kept = [(row["id"], value) for row, value in storage._read_passages(db, ws)]
        for number, value in kept:
            db.execute("UPDATE passages SET data = ? WHERE id = ?",
                       (store.lock(value, f"passage:{ws}"), number))
        db.execute("DELETE FROM meta WHERE name = 'zipped'")
    storage._stores.clear()
    storage._libraries.clear()


def test_older_databases_are_zipped_once_and_a_copy_is_kept(clock):
    ws, texts = make(), [*ODD, *map(prose, range(80))]
    add(ws, *texts, name="old.txt")
    small = storage.usage().used
    save_like_before(ws)
    copy = storage.DATA_DIR / storage.BEFORE_ZIP
    assert not copy.exists()
    assert [c.text for c in docs(ws)] == texts and copy.exists()
    assert storage.usage().used < small * 1.2
    made = copy.stat().st_mtime_ns
    storage._stores.clear()
    assert [c.text for c in docs(ws)] == texts and copy.stat().st_mtime_ns == made
    clock.days = 8
    storage.purge()
    assert not copy.exists()


def test_when_zipping_fails_everything_stays_as_it_was(monkeypatch):
    ws, texts = make(), [prose(n) for n in range(5)]
    add(ws, *texts)
    save_like_before(ws)
    real = FileZip.unpack
    monkeypatch.setattr(FileZip, "unpack",
                        lambda self, blob: {**real(self, blob), **({"text": "?"} if blob[:1] == b"\x01" else {})})
    assert [c.text for c in docs(ws)] == texts  # read from the untouched passages
    monkeypatch.setattr(FileZip, "unpack", real)
    storage._stores.clear()
    storage._libraries.clear()
    assert [c.text for c in docs(ws)] == texts


def test_a_backup_from_before_is_zipped_after_restoring():
    ws, texts = make(), [prose(n) for n in range(40)]
    add(ws, *texts)
    small = storage.usage().used
    save_like_before(ws)
    data = (storage.DATA_DIR / "docuask.db").read_bytes()  # not opened by the new version yet
    storage._store()
    storage.clear_workspace(ws, "ada")
    storage.restore(data)
    assert [c.text for c in docs(ws)] == texts and storage.usage().used < small * 1.2


def test_long_documents_take_much_less_space():
    ws = make()
    add(ws, *[prose(n) for n in range(100)])
    raw = sum(len(prose(n).encode()) for n in range(100))
    with storage._reading() as db:
        assert db.execute("SELECT SUM(LENGTH(data)) FROM passages").fetchone()[0] < raw / 2
    assert sum(c.zipped_bytes for c in docs(ws)) < raw / 2 and ENOUGH > 0
