"""Two people using one workspace at the same moment must not lose each other's work."""

import threading
from types import SimpleNamespace

import docx
import pytest

import llm
import storage
from helpers import (
    account, add_file, as_user, button, chats, field, files, press, space, upload,
    use_local_model,
)

QUESTIONS = ("Summarize the documents", "What are the key topics?")


@pytest.fixture
def team():
    for name in ("Anna", "Ben"):
        account(name)
    ws, _token = space("anna")
    storage.accept_invite(storage.create_invite(ws, "editor", "Anna"), "Ben")
    return ws, use_local_model(as_user("Anna", ws)), use_local_model(as_user("Ben", ws))


@pytest.fixture
def while_reading(monkeypatch):
    """Run something while an uploaded Word file is being read."""
    def set_hook(hook):
        def read(_data):
            hook()
            return SimpleNamespace(paragraphs=[SimpleNamespace(text="Word file text")], tables=[])
        monkeypatch.setattr(docx, "Document", read)
    return set_hook


def together(*actions):
    threads = [threading.Thread(target=action) for action in actions]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()


def test_the_other_person_sees_changes(team, answers, while_reading):
    ws, anna, ben = team
    while_reading(lambda: None)
    upload(anna, "anna.docx")
    press(anna, QUESTIONS[0])
    ben.run()
    assert not ben.main.chat_message  # Ben is still in their own chat
    ben.button(key=f"open_chat_{storage.chats(ws)[0].id}").click().run()
    assert any("Anna ·" in m.value for m in ben.main.markdown)
    assert any("Files (2)" in e.label for e in ben.sidebar.expander)


def test_question_during_an_upload(team, answers, while_reading):
    ws, anna, ben = team
    while_reading(lambda: together(lambda: press(ben, QUESTIONS[0])))
    upload(anna, "anna.docx")
    assert not anna.exception and not ben.exception
    assert files(ws) == ["anna.docx", "guide.txt"]
    assert [chat[0] for chat in chats(ws)] == [QUESTIONS[0]]


def test_two_uploads_at_once(team, while_reading):
    ws, anna, ben = team
    while_reading(threading.Barrier(2, timeout=5).wait)
    together(lambda: upload(anna, "anna.docx"), lambda: upload(ben, "ben.docx"))
    assert not anna.exception and not ben.exception
    assert files(ws) == ["anna.docx", "ben.docx", "guide.txt"]


def test_file_deleted_during_an_upload_stays_deleted(team, while_reading):
    ws, anna, _ben = team
    while_reading(lambda: storage.remove_file(ws, "guide.txt", "Ben"))
    upload(anna, "anna.docx")
    assert files(ws) == ["anna.docx"]


def test_same_name_added_meanwhile_is_not_replaced(team, while_reading):
    ws, anna, _ben = team
    while_reading(lambda: add_file(ws, "report.docx", "Ben's text"))
    upload(anna, "report.docx")
    texts = {c.text for c in storage.library(storage.workspace(ws)).chunks
             if c.filename == "report.docx"}
    assert texts == {"Ben's text", "Word file text"}


def test_upload_by_someone_removed_meanwhile_is_refused(team, while_reading):
    ws, _anna, ben = team
    while_reading(lambda: storage.set_member(ws, "ben", "viewer", "Anna"))
    upload(ben, "ben.docx")
    assert files(ws) == ["guide.txt"] and "no longer have the right" in ben.error[0].value


@pytest.mark.parametrize("same_chat", [False, True])
def test_two_questions_at_once(team, monkeypatch, same_chat):
    ws, *apps = team
    both_asked = threading.Barrier(2, timeout=5)

    def answer(_key, _model, messages, *_args, **_kwargs):
        both_asked.wait()
        yield "topics" if QUESTIONS[1] in messages[-1]["content"] else "summary"

    monkeypatch.setattr(llm, "generate_answer", answer)
    if same_chat:
        for app in apps:
            app.session_state["chat_id"] = "shared"
    together(*[lambda a=a, q=q: press(a, q) for a, q in zip(apps, QUESTIONS)])
    assert not any(app.exception for app in apps)
    saved = chats(ws)
    if same_chat:  # each answer sits under its own question
        turns = saved[0]
        saved = sorted([turns[:2], turns[2:]])
    assert saved == [[QUESTIONS[0], "summary"], [QUESTIONS[1], "topics"]]


def test_file_added_while_embedding(team, monkeypatch):
    ws, app, _ben = team
    calls = []

    def embed(_key, _model, texts, **_kwargs):
        if not calls:
            add_file(ws, "new.txt", "new text")
        calls.append(texts)
        return [[float(len(text))] for text in texts]

    monkeypatch.setattr(llm, "embed_texts", embed)
    field(app.text_input, "Embedding model (optional)").set_value("m").run()
    press(app, "Build embeddings")
    press(app, "Build embeddings")
    assert calls[1] == ["new text"]  # only the new one was left
    found = storage.library(storage.workspace(ws))
    assert found.embeddings.tolist() == [[float(len(c.text))] for c in found.chunks]


def test_chat_deleted_while_answering(team, monkeypatch):
    ws, anna, _ben = team

    def answer(*_args, **_kwargs):
        storage.delete_chat(ws, storage.chats(ws)[0].id, "Ben")
        yield "late"

    monkeypatch.setattr(llm, "generate_answer", answer)
    press(anna, QUESTIONS[0])
    assert not anna.exception and chats(ws) == []


def test_workspace_deleted_while_answering(team, monkeypatch):
    ws, anna, _ben = team

    def answer(*_args, **_kwargs):
        storage.delete_workspace(ws)
        yield "late"

    monkeypatch.setattr(llm, "generate_answer", answer)
    press(anna, QUESTIONS[0])
    assert not anna.exception
    assert "deleted" in anna.warning[0].value and button(anna, "Open workspace")
