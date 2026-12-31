"""The first page: shown at once, an example to try, and answers without an AI."""

import pytest

import app as main_app
import llm
import mind
import private_ai
import retrieval
import storage
from helpers import account, labels, press, visit
from retrieval import Chunk


@pytest.fixture
def newcomer(monkeypatch):
    import here
    monkeypatch.setattr(here, "available", True)
    account("Ed", "admin")
    yield visit()
    for workspace in list(storage._here):
        storage._close_here(workspace)


def test_an_example_can_be_tried_without_uploading_anything(newcomer):
    app = newcomer
    assert "Start without an account" in labels(app)
    press(app, "Try an example")
    assert not app.exception
    example = main_app.example()
    space = storage.workspace(app.session_state["workspace_id"])
    assert space.here  # saved nowhere on the server
    chunks = storage.library(space).chunks
    assert {chunk.filename for chunk in chunks} == {example["name"]}
    assert {chunk.page for chunk in chunks} == {1, 2}
    assert set(example["ask"]) <= set(labels(app))
    assert "_example" not in app.session_state


@pytest.mark.skipif(not mind.FILE.is_file(), reason="the search AI isn't here")
def test_the_line_answers_when_no_ai_writes(newcomer, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = newcomer
    press(app, "Try an example")
    press(app, "What does a lost key cost?")
    assert not app.exception
    shown = " ".join(one.value for one in app.markdown)
    assert "350 rupees" in shown and not app.warning
    assert any("fits best" in one.value for one in app.caption)


def test_private_ai_is_one_click_away_without_a_key(newcomer, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setattr(private_ai, "available", True)
    asked = []
    monkeypatch.setattr(private_ai, "show", lambda job: asked.append(job))
    app = newcomer
    press(app, "Try an example")
    press(app, "Can I keep a dog?")
    press(app, "Use the free Private AI")
    assert not app.exception and app.session_state["who_writes"] == private_ai.NAME
    job = [one for one in asked if one][-1]
    assert job["question"] == "Can I keep a dog?"


@pytest.mark.parametrize(("line", "shown"), [
    ("Deposit Before moving in, the tenant pays 55,500 rupees.", "Before moving in, the tenant pays 55,500 rupees."),
    ("1. Start and length The rental starts on 1 March 2027.", "The rental starts on 1 March 2027."),
    ("Rent and other costs The rent is 18,500 rupees.", "The rent is 18,500 rupees."),
    ("The owner may enter the flat only after notice.", "The owner may enter the flat only after notice."),
    ("Contact Maria Schmidt in the main office.", "Contact Maria Schmidt in the main office."),
    ("2. Send the form by post to the office.", "2\\. Send the form by post to the office."),
])
def test_the_heading_does_not_stick_to_the_line(line, shown):
    assert retrieval.quoted([(line, Chunk(line, "a.pdf", 1))]) == f"> {shown} [a.pdf, Page 1]"


@pytest.mark.parametrize(("question", "intent"), [
    ("whats the title name of it ?", "metadata"), ("What is the title of this document?", "metadata"),
    ("What is the name of the file?", "metadata"), ("What is the name of the tenant in this document?", "qa"),
    ("What is the job title of Maria?", "qa"),
])
def test_the_name_of_the_document_is_known(question, intent):
    assert llm.heuristic_intent(question) == intent


def test_the_rest_is_folded_away_for_newcomers_only(newcomer):
    folded = [one for one in newcomer.expander if "shared workspace" in one.label]
    assert folded and {"Create a new workspace", "Sign in to see your workspaces"} <= {
        one.label for one in folded[0].button}


@pytest.mark.skipif(not mind.FILE.is_file(), reason="the search AI isn't here")
def test_answering_line_and_its_quote():
    page = Chunk("Rent is paid monthly.\nA missing key costs 350 rupees.\nPets are fine.", "a.pdf", 3)
    found = retrieval.answering("What does a lost key cost?", [page])
    assert retrieval.quoted(found) == "> A missing key costs 350 rupees. [a.pdf, Page 3]"
    assert retrieval.answering("Who won the football game yesterday?", [page]) == []
    assert retrieval.answering("चाबी की कीमत क्या है?", [page]) is None


def test_the_page_says_something_before_the_app_has_started():
    import server
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    client = TestClient(Starlette(routes=[Route("/", server.front)]))
    page = client.get("/").text
    assert "<title>DocuAsk" in page and page.count('id="hello"') == 1
    assert 'id="root"' in page and "Add files" in page
    # A link leads to a workspace: nothing covers that page.
    linked = client.get("/?w=abc").text
    assert 'id="hello"' not in linked and 'id="root"' in linked


def test_its_name_is_told_also_later_in_a_chat(newcomer, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    app = newcomer
    press(app, "Try an example")
    press(app, "Can I keep a dog?")
    app.chat_input[0].set_value("whats the title name of it ?").run()
    assert not app.exception
    assert any("It is called `Rental agreement (example).pdf`" in one.value for one in app.markdown)


@pytest.mark.parametrize("name", ["a (example) [1].pdf", "price $5 and $6.txt", "x_1_*b*.pdf"])
def test_strange_names_are_shown_as_they_are(name):
    from text_utils import format_citations

    assert f"`{name}`" in format_citations(f"It is called `{name}`.")
