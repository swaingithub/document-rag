"""What a question wants is learned from examples, not from lists of words."""

import json
from pathlib import Path

import pytest

import meaning
import plan
from retrieval import BM25Index, Chunk

TABLE = Path(meaning.__file__).with_name("meaning")
INDEX = BM25Index.build([Chunk("Delhi has a river. The policy of the bank today. News.",
                               "a.txt", 1)])


def test_examples_are_complete():
    examples = json.loads(plan.EXAMPLES.read_text())
    assert set(plan.HOW) == set(plan.FORMS) == set(examples) - {"patterns", "subjects"}
    assert set(examples["patterns"]) == set(plan.FORMS) - {"overview"}
    assert all(len(examples[form]) >= 20 for form in plan.FORMS)


def test_without_the_table_nothing_is_guessed():
    assert plan.reader() is None and plan.form_of("What is new?") == ""


@pytest.fixture(scope="module")
def reader():
    if not (TABLE / "vectors.npy").is_file():
        pytest.skip("python meaning.py installs the table")
    return plan.Reader(meaning.Table(TABLE))


@pytest.mark.parametrize("question, form", [
    ("How many days off do I have?", "fact"), ("When does the train leave?", "fact"),
    ("What is osmosis?", "explain"), ("Explain the pension rules", "explain"),
    ("How do I renew my licence?", "steps"), ("How can I repair the pump?", "steps"),
    ("List the materials for the roof", "list"),
    ("What is the difference between copper and tin?", "compare"),
    ("whats the todays news?", "overview"), ("How many topics are thre ?", "overview"),
    ("what happened today", "overview"), ("give me the gist", "overview"),
    ("आज की खबरें क्या हैं?", "overview"),
])
def test_forms_of_questions(reader, question, form):
    assert reader.form(question, INDEX) == form


def test_a_question_that_names_something_is_not_about_everything(reader):
    assert reader.form("news about Delhi", INDEX) != "overview"
    assert reader.form("give me an overview of the bank policy", INDEX) != "overview"


def test_the_subject_of_a_question(reader):
    assert reader.subjects("What is the news about Delhi?") == ["Delhi"]
    assert "sick" in reader.subjects("How many days of sick leave do I get?")
    assert reader.subjects("what is new") == []


def test_trained_once_and_kept(reader, monkeypatch, tmp_path):
    for file in TABLE.glob("*.npy"):
        (tmp_path / file.name).symlink_to(file)
    monkeypatch.setattr(meaning, "FOLDER", tmp_path)
    monkeypatch.setattr(meaning, "table", lambda: reader.table)
    assert plan._kept() is None
    plan.keep()
    meaning.warm_up()
    monkeypatch.setattr(plan.Reader, "_train", lambda *_: pytest.fail("trained again"))
    again = plan.Reader(reader.table)
    for question in ("What is a vector space?", "How do I apply for leave?", "What is new?"):
        assert again.form(question) == reader.form(question)
    changed = tmp_path / "forms.json"
    changed.write_text(plan.EXAMPLES.read_text() + " ")
    monkeypatch.setattr(plan, "EXAMPLES", changed)
    assert plan._kept() is None  # other examples: it has to learn again
    (tmp_path / plan.TRAINED).write_bytes(b"broken")
    assert plan._kept() is None
