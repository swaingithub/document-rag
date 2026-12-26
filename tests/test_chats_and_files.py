"""Several chats, deleting or replacing one file, and searching chosen files."""

import json
import os
from contextlib import nullcontext
from types import SimpleNamespace

import numpy as np

import app as app_module
import llm
from retrieval import BM25Index, Chunk
from storage import (
    AppState, delete_chat, list_chats, load_state, only_files, open_chat,
    remove_file, save_state, start_chat,
)
from test_ui import answers, button, field, use_local_model, workspace  # noqa: F401


def ask(text):
    return {"role": "user", "content": text}


def library():
    chunks = [Chunk("alpha leave policy", "a.txt", 1), Chunk("beta leave policy", "b.txt", 1),
              Chunk("alpha travel", "a.txt", 2)]
    return AppState(
        chunks=chunks, index=BM25Index.build(chunks), embedding_model="m",
        embeddings=np.array([[1, 0], [2, 0], [3, 0]], dtype=np.float32), embedded_chunks=3,
    )


# --- storage -----------------------------------------------------------------

def test_chats_survive_saving(tmp_path):
    path = tmp_path / "store.json"
    state = AppState(messages=[ask("first")], chat_updated="2026-01-01T10:00:00")
    start_chat(state)
    state.messages, state.chat_updated = [ask("second")], "2026-01-02T10:00:00"
    save_state(state, path=path)

    loaded, _theme = load_state(path)
    assert [title for _id, title in list_chats(loaded)] == ["second", "first"]
    first_id = list_chats(loaded)[1][0]
    assert open_chat(loaded, first_id) and loaded.messages[0]["content"] == "first"
    delete_chat(loaded, first_id)
    assert loaded.messages == [] and [t for _i, t in list_chats(loaded)] == ["second"]
    assert not open_chat(loaded, first_id)


def test_store_from_before_chats_opens(tmp_path):
    path = tmp_path / "old.json"
    path.write_text(json.dumps({"version": 1, "chunks": [], "messages": [ask("old question")]}))
    loaded, _theme = load_state(path)
    assert [title for _id, title in list_chats(loaded)] == ["old question"]


def test_empty_chats_are_not_kept():
    state = AppState()
    start_chat(state)
    start_chat(state)
    assert list_chats(state) == []


def test_remove_file_keeps_vectors_in_step():
    state = library()
    remove_file(state, "a.txt")
    assert [c.filename for c in state.chunks] == ["b.txt"]
    assert state.embeddings.tolist() == [[2, 0]] and state.embedded_chunks == 1
    assert state.index.search("alpha") == []
    remove_file(state, "b.txt")
    assert state.chunks == [] and state.index is None and state.embeddings is None


def test_only_files_leaves_the_library_alone():
    state = library()
    picked = only_files(state, ["a.txt"])
    assert {c.filename for c, _ in picked.index.search("leave policy")} == {"a.txt"}
    assert picked.embeddings.tolist() == [[1, 0], [3, 0]]
    assert len(state.chunks) == 3


# --- replacing uploads -------------------------------------------------------

def upload(monkeypatch, state, *files, **kwargs):
    monkeypatch.setattr(app_module, "editing", lambda: nullcontext(state))
    return app_module.add_documents(
        [SimpleNamespace(name=n, getvalue=lambda t=t: t.encode()) for n, t in files], **kwargs
    )


def test_new_version_replaces_the_old(monkeypatch):
    state = AppState()
    upload(monkeypatch, state, ("policy.txt", "Leave is 20 days"), ("other.txt", "Other text"))
    new = ("policy.txt", "Leave is 25 days")
    assert upload(monkeypatch, state, new, replace=["policy.txt"]) == (1, [], ["policy.txt"])
    assert sorted(c.text for c in state.chunks) == ["Leave is 25 days", "Other text"]
    # Unchanged file: nothing happens.
    assert upload(monkeypatch, state, new, replace=["policy.txt"]) == (0, [], [])


def test_old_version_is_kept_when_asked_or_when_the_new_file_is_unreadable(monkeypatch):
    state = AppState()
    upload(monkeypatch, state, ("policy.txt", "Leave is 20 days"))
    added, errors, replaced = upload(
        monkeypatch, state, ("policy.txt", "   "), replace=["policy.txt"]
    )
    assert (added, replaced) == (0, []) and errors
    assert len(state.chunks) == 1
    upload(monkeypatch, state, ("policy.txt", "Another office"))
    assert len(state.chunks) == 2


def test_two_files_with_one_name_in_the_same_upload_are_both_kept(monkeypatch):
    state = AppState()
    upload(monkeypatch, state, ("report.txt", "North"), ("report.txt", "South"))
    assert [c.text for c in state.chunks] == ["North", "South"]


# --- screens -----------------------------------------------------------------

def add_second_file(workspace):
    state, theme = load_state(workspace.path)
    state.chunks.append(Chunk("json loads parses *text*", "my_notes*.txt", 1))
    save_state(state, theme, workspace.path)


def test_new_chat_switch_and_delete(workspace, answers):
    app = use_local_model(workspace())
    assert button(app, "New chat").disabled
    button(app, "Summarize the documents").click().run()
    button(app, "New chat").click().run()
    assert button(app, "What are the key topics?")
    button(app, "What are the key topics?").click().run()
    assert workspace.saved()["messages"][0]["content"] == "What are the key topics?"
    assert workspace.saved()["chats"][0]["messages"][0]["content"] == "Summarize the documents"

    button(app, "Summarize the documents").click().run()  # its row in the chat list
    assert any("Summarize the documents" in m.value for m in app.main.markdown)
    button(app, "Delete chat Summarize the documents").click().run()
    button(app, "Delete chat").click().run()
    assert not app.exception
    saved = workspace.saved()
    chats = [saved["messages"], *[c["messages"] for c in saved["chats"]]]
    assert [c[0]["content"] for c in chats if c] == ["What are the key topics?"]
    assert saved["chunks"]


def test_delete_one_file(workspace):
    workspace()
    add_second_file(workspace)
    app = use_local_model(workspace_app(workspace))
    app.button(key="delete_file_my_notes*.txt").click().run()
    assert len(workspace.saved()["chunks"]) == 2
    button(app, "Delete file").click().run()
    assert not app.exception
    assert [c["filename"] for c in workspace.saved()["chunks"]] == ["guide.txt"]


def workspace_app(workspace):
    from streamlit.testing.v1 import AppTest

    from test_ui import ROOT, TOKEN

    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    app.session_state["workspace_token"] = TOKEN
    app.session_state["workspace_path"] = str(workspace.path)
    return app.run()


def test_question_only_sees_chosen_files(workspace, answers):
    workspace()
    add_second_file(workspace)
    app = use_local_model(workspace_app(workspace))
    app.multiselect[0].select("guide.txt").run()
    assert app.chat_input[0].placeholder == "Ask about guide.txt"
    for question in ("Summarize the documents", "What does json do with python objects here?"):
        app.chat_input[0].set_value(question).run()
        assert not app.exception
        assert "guide.txt" in answers[-1] and "my_notes" not in answers[-1]
    app.chat_input[0].set_value("How many pages are indexed?").run()
    answer = workspace.saved()["messages"][-1]
    assert "my_notes" not in answer["content"]
    assert answer["note"] == "Searched only: guide.txt"

    # Choosing every file is the same as choosing none.
    app.multiselect[0].select("my_notes*.txt").run()
    assert app.chat_input[0].placeholder == "Ask about your documents"
    app.multiselect[0].unselect("my_notes*.txt").run()

    # The chosen file disappears: the filter falls back to all files.
    state, theme = load_state(workspace.path)
    remove_file(state, "guide.txt")
    state.chunks.append(Chunk("third", "third.txt", 1))
    save_state(state, theme, workspace.path)
    os.utime(workspace.path, (2_000_000_000, 2_000_000_000))
    app.run()
    assert not app.exception and app.multiselect[0].value == []


def test_answer_does_not_undo_changes_from_another_device(workspace, monkeypatch):
    def slow_answer(*_args, **_kwargs):
        # Meanwhile, another device adds a file and starts its own chat.
        state, theme = load_state(workspace.path)
        state.chunks.append(Chunk("from elsewhere", "elsewhere.txt", 1))
        start_chat(state)
        state.messages = [ask("their question")]
        save_state(state, theme, workspace.path)
        os.utime(workspace.path, (2_000_000_000, 2_000_000_000))
        yield "my answer"

    monkeypatch.setattr(llm, "generate_answer", slow_answer)
    app = use_local_model(workspace())
    button(app, "Summarize the documents").click().run()
    assert not app.exception
    state, _theme = load_state(workspace.path)
    assert {c.filename for c in state.chunks} == {"guide.txt", "elsewhere.txt"}
    assert state.messages[-1]["content"] == "my answer"
    assert [t for _i, t in list_chats(state)].count("their question") == 1


def test_docker_image_gets_every_module():
    from test_ui import ROOT

    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY *.py ./" in dockerfile and "REQUIRE_LOGIN=1" in dockerfile
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {".streamlit/secrets.toml", ".streamlit/users.toml", "rag_store*"} <= set(ignored)
