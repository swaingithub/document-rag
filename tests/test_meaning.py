"""Search by meaning, with a tiny table instead of the real one."""

import json

import numpy as np
import pytest
from helpers import add_file, space, use_local_model, with_token

import meaning
import plan
import private_ai
import storage
from retrieval import BM25Index, Chunk, focus, gather

# Words of the same row mean the same.
ROWS = ["holiday vacation leave छुट्टी", "salary wages pay वेतन", "car parking garage",
        "doctor physician fever sick", "password login secret"]


@pytest.fixture
def small(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    vocabulary, rows = [["[PAD]", -13.0], ["[UNK]", -13.0]], [np.zeros(256), np.zeros(256)]
    for line in ROWS:
        centre = rng.normal(size=256)
        for word in line.split():
            vocabulary.append(["\u2581" + word, -8.0])
            rows.append(centre + rng.normal(size=256) * 0.2)
    for ending in ("s", "days", "ing"):
        vocabulary.append([ending, -6.0])
        rows.append(rng.normal(size=256) * 0.1)

    def fetch(name, folder):
        path = folder / name
        if name == "tokenizer.json":
            path.write_text(json.dumps({"model": {"vocab": vocabulary}}))
        else:
            header = b'{"embeddings": {}}'
            path.write_bytes(len(header).to_bytes(8, "little") + header
                             + np.array(rows, dtype=np.float32).tobytes())
        return path

    meaning.make(tmp_path / "meaning", fetch)
    table = meaning.Table(tmp_path / "meaning")
    monkeypatch.setattr(meaning, "table", lambda: table)
    monkeypatch.setattr(plan, "reader", lambda: None)  # too few words to learn from
    return table


def close(table, a, b):
    first, second = table.embed([a, b])
    return float(first @ second)


def test_words_are_split_and_compared(small):
    assert close(small, "holiday", "vacation") > 0.8 > 0.3 > close(small, "holiday", "salary")
    assert close(small, "holidays", "vacation") > 0.7  # holiday + s
    assert close(small, "holiday,", "वेतन") < 0.3 < 0.8 < close(small, "holiday?", "छुट्टी")
    assert not small.embed(["", "zzz 123"]).any()
    assert small.embed(["x" * 5000]).shape[0] == 1  # one very long word


def test_the_installed_table_is_complete_or_absent(tmp_path, monkeypatch):
    monkeypatch.undo()
    with pytest.raises(OSError):
        meaning.make(tmp_path / "m", lambda _name, _folder: (_ for _ in ()).throw(OSError()))
    assert not (tmp_path / "m" / "vectors.npy").exists()


def test_a_changed_download_is_refused(tmp_path, monkeypatch):
    source = tmp_path / "source"
    source.mkdir()
    (source / "tokenizer.json").write_text("{}")
    monkeypatch.setattr(meaning, "SOURCE", source.as_uri() + "/")
    with pytest.raises(ValueError, match="not the expected file"):
        meaning._download("tokenizer.json", tmp_path)
    assert not (tmp_path / "tokenizer.json").exists()


def rules():
    others = [Chunk(f"Rule {n} is about chairs and tables.", "r.txt", n) for n in range(20, 60)]
    return [Chunk("Each year has 24 days of paid leave.", "r.txt", 1),
            Chunk("The garage is behind the house.", "r.txt", 2), *others]


def test_other_words_find_the_passage(small):
    index = BM25Index.build(rules())
    question = "How many holidays?"
    assert gather(index, [question]) == []
    vectors = meaning.of(index, wait=10)
    found = gather(index, [question], vectors.closeness(question))
    assert found[0][0].page == 1
    assert vectors.closeness("zzz") is None  # no word is known: search by words only


def test_a_sentence_in_other_words_is_kept(small):
    filler = "Chairs and tables are green and blue. " * 40
    found = [(Chunk(f"{filler} Vacation is 24 a year. {filler}", "a.txt", 1), 1.0)]
    assert "Vacation is 24" in focus("How many holidays?", found, 200, small)[0][0].text


def test_a_word_in_other_words_is_not_missing(small):
    text = [Chunk("Wages come on the first. A physician helps.", "a.txt", 1)]
    assert private_ai.unmentioned("When is the salary paid, or the parking?", text) == [
        "paid", "parking"]


def test_the_app_uses_it(small, answers):
    ws, token = space(docs=False)
    storage.add_files(ws, [("r.txt", rules())], "")
    page = use_local_model(with_token(ws, token))
    page.chat_input[0].set_value("How many holidays does each person get here?").run()
    assert not page.exception and "24 days of paid leave" in answers[0]


def test_without_the_table_words_still_work(answers):
    ws, token = space(docs=False)
    add_file(ws, "r.txt", "Paid leave is 24 days.")
    page = use_local_model(with_token(ws, token))
    page.chat_input[0].set_value("How many days of paid leave are there?").run()
    assert not page.exception and "24 days" in answers[0]
