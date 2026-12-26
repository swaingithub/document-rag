"""Two people using one workspace at the same moment must not lose each other's work."""

import subprocess
import sys
import threading
from types import SimpleNamespace

import docx
import pytest

import llm
from retrieval import BM25Index, Chunk
from storage import AppState, list_chats, load_state, save_state, store_lock
from test_chats_and_files import workspace_app
from test_ui import ROOT, answers, button, field, use_local_model, workspace  # noqa: F401

QUESTIONS = ("Summarize the documents", "What are the key topics?")


@pytest.fixture
def pair(workspace):
    return use_local_model(workspace()), use_local_model(workspace_app(workspace))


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


def upload(app, name):
    app.sidebar.file_uploader[0].upload(name, b"x", "application/octet-stream").run()
    button(app, "Add documents").click().run()


def files(workspace):
    return sorted({c.filename for c in load_state(workspace.path)[0].chunks})


def chats(workspace):
    state, _theme = load_state(workspace.path)
    every = [state.messages, *[c["messages"] for c in state.chats]]
    return sorted([m["content"] for m in chat] for chat in every if chat)


def test_the_other_person_sees_changes(workspace, pair, answers, while_reading):
    anna, ben = pair
    while_reading(lambda: None)
    upload(anna, "anna.docx")
    button(anna, QUESTIONS[0]).click().run()
    ben.run()
    assert {c.filename for c in ben.session_state["rag_state"].chunks} == {"anna.docx", "guide.txt"}
    assert button(ben, QUESTIONS[0])  # Anna's chat is in Ben's list
    assert ben.session_state["rag_state"].messages == []  # but Ben is still in their own


def test_question_during_an_upload(workspace, pair, answers, while_reading):
    anna, ben = pair
    while_reading(lambda: together(lambda: button(ben, QUESTIONS[0]).click().run()))
    upload(anna, "anna.docx")
    assert not anna.exception and not ben.exception
    assert files(workspace) == ["anna.docx", "guide.txt"]
    assert [chat[0] for chat in chats(workspace)] == [QUESTIONS[0]]


def test_two_uploads_at_once(workspace, pair, while_reading):
    anna, ben = pair
    while_reading(threading.Barrier(2, timeout=5).wait)
    together(lambda: upload(anna, "anna.docx"), lambda: upload(ben, "ben.docx"))
    assert not anna.exception and not ben.exception
    assert files(workspace) == ["anna.docx", "ben.docx", "guide.txt"]


def test_file_deleted_during_an_upload_stays_deleted(workspace, pair, while_reading):
    anna, ben = pair

    def delete():
        ben.button(key="delete_file_guide.txt").click().run()
        button(ben, "Delete file").click().run()

    while_reading(lambda: together(delete))
    upload(anna, "anna.docx")
    assert files(workspace) == ["anna.docx"]


def test_same_name_added_meanwhile_is_not_replaced(workspace, pair, while_reading):
    anna, _ben = pair

    def bens_version():
        with store_lock(workspace.path):
            state, theme = load_state(workspace.path)
            state.chunks.append(Chunk("Ben's text", "report.docx", 1))
            save_state(state, theme, workspace.path)

    while_reading(bens_version)
    upload(anna, "report.docx")
    texts = {c["text"] for c in workspace.saved()["chunks"] if c["filename"] == "report.docx"}
    assert texts == {"Ben's text", "Word file text"}


@pytest.mark.parametrize("same_chat", [False, True])
def test_two_questions_at_once(workspace, pair, monkeypatch, same_chat):
    both_asked = threading.Barrier(2, timeout=5)

    def answer(_key, _model, messages, *_args, **_kwargs):
        both_asked.wait()
        yield "topics" if QUESTIONS[1] in messages[-1]["content"] else "summary"

    monkeypatch.setattr(llm, "generate_answer", answer)
    if same_chat:
        for app in pair:
            app.session_state["chat_id"] = "shared"
            app.session_state["rag_state"].chat_id = "shared"
    together(*[lambda a=a, q=q: button(a, q).click().run() for a, q in zip(pair, QUESTIONS)])
    assert not any(app.exception for app in pair)
    saved = chats(workspace)
    if same_chat:  # each answer sits under its own question
        turns = saved[0]
        saved = sorted([turns[:2], turns[2:]])
    assert saved == [[QUESTIONS[0], "summary"], [QUESTIONS[1], "topics"]]


def test_file_added_while_embedding(workspace, pair, monkeypatch):
    app, _other = pair

    def embed(_key, _model, texts, **_kwargs):
        if len(texts) == 1 and "json" in texts[0]:
            with store_lock(workspace.path):
                state, theme = load_state(workspace.path)
                state.chunks.append(Chunk("new text", "new.txt", 1))
                save_state(state, theme, workspace.path)
        return [[float(len(text))] for text in texts]

    monkeypatch.setattr(llm, "embed_texts", embed)
    field(app.text_input, "Embedding model (optional)").set_value("m").run()
    button(app, "Build embeddings").click().run()
    assert files(workspace) == ["guide.txt", "new.txt"]
    state, _theme = load_state(workspace.path)
    assert state.embedded_chunks == 1 and state.embedding_model == "m"
    button(app, "Build embeddings").click().run()  # only the new one is left
    state, _theme = load_state(workspace.path)
    assert state.embeddings.tolist() == [[float(len(c.text))] for c in state.chunks]


def test_everyone_starts_in_their_own_chat(workspace, answers):
    first = use_local_model(workspace())
    button(first, QUESTIONS[0]).click().run()
    second = use_local_model(workspace_app(workspace))
    button(second, QUESTIONS[0]).click().run()
    assert len(chats(workspace)) == 2


def test_failed_save_is_reported_and_loses_nothing(workspace, answers, monkeypatch):
    import storage

    app = use_local_model(workspace())
    real = storage.save_state

    def full_disk(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(storage, "save_state", full_disk)
    button(app, QUESTIONS[0]).click().run()
    assert "disk full" in app.exception[0].message
    monkeypatch.setattr(storage, "save_state", real)
    app.run()
    assert not app.exception and files(workspace) == ["guide.txt"]
    assert app.session_state["rag_state"].messages == []


def test_separate_copies_of_the_app_take_turns(tmp_path):
    path = tmp_path / "store.json"
    chunks = [Chunk("text", "guide.txt", 1)]
    save_state(AppState(chunks=chunks, index=BM25Index.build(chunks)), path=path)
    code = (
        "import sys; from pathlib import Path; from storage import *\n"
        "path = Path(sys.argv[1])\n"
        "for i in range(40):\n"
        "    with store_lock(path):\n"
        "        state, theme = load_state(path)\n"
        "        state.messages.append({'role': 'user', 'content': f'{sys.argv[2]}-{i}'})\n"
        "        save_state(state, theme, path)\n"
    )
    running = [
        subprocess.Popen([sys.executable, "-c", code, str(path), name], cwd=ROOT) for name in "abc"
    ]
    assert [process.wait(30) for process in running] == [0, 0, 0]
    assert len({m["content"] for m in load_state(path)[0].messages}) == 120
    assert len(list_chats(load_state(path)[0])) == 1
