"""Press every button in the app and check that it does its job."""

import json
import re
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import auth
import llm
import storage
from retrieval import BM25Index, Chunk
from storage import AppState, save_state

ROOT = Path(__file__).resolve().parents[1]
TOKEN = "0" * storage.WORKSPACE_TOKEN_CHARS


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(auth, "USERS_PATH", tmp_path / "users.toml")
    monkeypatch.setattr(auth.load_users, "__defaults__", (tmp_path / "users.toml",))
    for preset in llm.PROVIDERS.values():
        monkeypatch.delenv(preset["env"], raising=False)
    path = tmp_path / storage.token_store_path(TOKEN)

    def start(messages=(), chunks=True):
        path.parent.mkdir(exist_ok=True)
        docs = [Chunk("json dumps converts python objects", "guide.txt", 1)] if chunks else []
        save_state(AppState(chunks=docs, messages=list(messages)), path=path)
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
        app.session_state["workspace_token"] = TOKEN
        app.session_state["workspace_path"] = str(path)
        if messages:  # reopen that chat; new visitors start in an empty one
            app.session_state["chat_id"] = storage.FIRST_CHAT_ID
        return app.run()

    start.saved = lambda: json.loads(path.read_text())
    start.path = path
    return start


def button(app, label):
    return next(b for b in app.button if b.label == label)


def field(items, label):
    return next(i for i in items if i.label == label)


def use_local_model(app):
    return field(app.selectbox, "Provider").select("Ollama (local)").run()


@pytest.fixture
def answers(monkeypatch):
    asked = []

    def fake(_key, model, messages, *_args, **_kwargs):
        asked.append(messages[-1]["content"])
        yield "It converts objects [guide.txt, Page 1]."

    monkeypatch.setattr(llm, "generate_answer", fake)
    return asked


def test_open_and_create_workspace(workspace):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()
    app.text_input[0].set_value("wrong")
    button(app, "Open workspace").click().run()
    assert "Invalid workspace token" in app.error[0].value

    button(app, "Create a new workspace").click().run()
    assert not app.exception
    assert re.fullmatch(r"([0-9a-f]{5}-){3}[0-9a-f]{5}", app.code[0].value)
    button(app, "I've saved it").click().run()
    assert not app.warning


@pytest.mark.parametrize("label", [
    "Summarize the documents", "What are the key topics?", "How many pages are indexed?",
])
def test_suggested_questions(workspace, answers, label):
    app = use_local_model(workspace())
    button(app, label).click().run()
    assert not app.exception
    question, answer = workspace.saved()["messages"]
    assert question["content"] == label
    assert "guide.txt" in answer["content"] and "is_error" not in answer


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "Summarize the documents"},
     {"role": "assistant", "content": "Failed", "is_error": True}],
    [{"role": "user", "content": "Summarize the documents"}],  # stopped half-way
])
def test_try_again(workspace, answers, messages):
    app = use_local_model(workspace(messages))
    button(app, "Try again").click().run()
    assert not app.exception
    saved = workspace.saved()["messages"]
    assert [m["role"] for m in saved] == ["user", "assistant"]
    assert "It converts" in saved[1]["content"]


def test_missing_key_is_explained(workspace):
    app = field(workspace().selectbox, "Provider").select("OpenRouter").run()
    button(app, "Summarize the documents").click().run()
    assert "Missing API key" in app.warning[0].value
    assert button(app, "Try again")
    assert button(app, "Test connection").disabled


def test_test_connection(workspace, monkeypatch):
    report = {"ok": True, "message": "ready", "models": []}
    monkeypatch.setattr(llm, "check_connection", lambda *_a, **_k: report)
    app = use_local_model(workspace())
    button(app, "Test connection").click().run()
    assert app.success[0].value == "ready"
    report.update(ok=False, message="no such model", models=["model-a"])
    button(app, "Test connection").click().run()
    assert app.error[0].value == "no such model"
    assert any(c.value == "model-a" for c in app.code)


def test_build_embeddings_and_rebuild_for_another_model(workspace, monkeypatch):
    sizes = {"small": 2, "large": 3}
    monkeypatch.setattr(
        llm, "embed_texts", lambda _k, model, texts, **_kw: [[1.0] * sizes[model] for _ in texts]
    )
    app = use_local_model(workspace())
    for model in sizes:
        field(app.text_input, "Embedding model (optional)").set_value(model).run()
        button(app, "Build embeddings").click().run()
        assert not app.exception
        assert app.success[0].value == "Embedded 1 passages."
        assert app.session_state["rag_state"].embeddings.shape == (1, sizes[model])


def test_add_web_pages_reports_problems(workspace):
    app = workspace()
    assert button(app, "Add web pages").disabled
    app.text_area[0].set_value("ftp://example.com/x").run()
    button(app, "Add web pages").click().run()
    assert "only http/https" in app.error[0].value
    assert button(app, "Sync Drive folder").disabled
    assert button(app, "Sync SharePoint folder").disabled


def test_theme_and_refresh(workspace):
    app = workspace()
    button(app, "Light mode").click().run()
    assert workspace.saved()["theme"] == "Light"
    button(app, "Dark mode").click().run()
    assert workspace.saved()["theme"] == "Dark"
    button(app, "Refresh").click().run()
    assert "up to date" in app.toast[0].value


def test_delete_all_asks_first(workspace):
    app = workspace()
    vectors = workspace.path.with_suffix(".embeddings.npy")
    vectors.write_bytes(b"old")
    button(app, "Delete all documents").click().run()
    assert workspace.saved()["chunks"]
    button(app, "Delete all").click().run()
    assert not app.exception
    assert workspace.saved()["chunks"] == [] and not vectors.exists()


def test_leave_workspace(workspace):
    app = workspace()
    button(app, "Leave workspace").click().run()
    app.button(key="confirm_action").click().run()
    assert "workspace_token" not in app.session_state
    assert button(app, "Create a new workspace")
    assert workspace.saved()["chunks"]


@pytest.fixture
def accounts(monkeypatch):
    """Set the accounts; every password is "test-pass"."""
    stored = auth.hash_password("test-pass", iterations=1000)

    def set_accounts(**roles):
        monkeypatch.setenv("APP_USERS", "\n".join(f"{n}:{r}:{stored}" for n, r in roles.items()))
    return set_accounts


CHANGES = {"Add documents", "Add web pages", "Build embeddings", "Delete all documents"}


def visit():
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=20).run()


def open_workspace(app, token=TOKEN):
    field(app.text_input, "Workspace token").set_value(token)
    return button(app, "Open workspace").click().run()


def sign_in(app, username, password="test-pass", start="Sign in to make changes"):
    if start in labels(app) and "Sign in" not in labels(app):
        button(app, start).click().run()
    field(app.text_input, "Username").set_value(username)
    field(app.text_input, "Password").set_value(password)
    return button(app, "Sign in").click().run()


def labels(app):
    return {b.label for b in app.button}


def test_guest_asks_without_signing_in(workspace, accounts, answers):
    workspace()
    accounts(ada="admin")
    app = use_local_model(open_workspace(visit()))
    assert not app.exception and not labels(app) & CHANGES
    assert not [b for b in app.button if b.label.startswith("Delete")]
    button(app, "Summarize the documents").click().run()
    assert "It converts" in workspace.saved()["messages"][-1]["content"]
    assert not [b for b in app.button if b.label.startswith("Delete")]  # nor the chat


def test_sign_in_when_it_is_needed_keeps_the_place(workspace, accounts, answers):
    workspace()
    accounts(vi="viewer", mo="member", ada="admin")
    for name, allowed in (("vi", set()), ("mo", CHANGES - {"Delete all documents"}), ("ada", CHANGES)):
        app = use_local_model(open_workspace(visit()))
        button(app, "Summarize the documents").click().run()
        sign_in(app, name, "nope")
        assert "Wrong username or password" in app.error[0].value and not labels(app) & CHANGES
        sign_in(app, name)
        assert not app.exception and labels(app) & CHANGES == allowed
        assert "Sign in to make changes" not in labels(app)
        assert app.session_state["rag_state"].messages[0]["content"] == "Summarize the documents"
        assert field(app.selectbox, "Provider").value == "Ollama (local)"


def test_sign_out_leaves_nothing_for_the_next_person(workspace, accounts):
    workspace()
    accounts(ada="admin")
    app = sign_in(open_workspace(visit()), "ada")
    field(app.selectbox, "Provider").select("OpenAI").run()
    field(app.text_input, "API key").set_value("ada-key").run()
    button(app, "Sign out").click().run()
    assert labels(app) == {"Open workspace", "Create a new workspace"}
    assert "workspace_token" not in app.session_state and "rag_state" not in app.session_state
    open_workspace(app)
    assert not labels(app) & CHANGES
    field(app.selectbox, "Provider").select("OpenAI").run()
    assert field(app.text_input, "API key").value == ""


def test_creating_a_workspace_asks_to_sign_in(workspace, accounts):
    accounts(vi="viewer", mo="member")
    app = visit()
    button(app, "Create a new workspace").click().run()
    assert "Sign in" in labels(app)
    assert "workspace_token" not in app.session_state
    sign_in(app, "mo")
    assert "workspace_token" in app.session_state and app.session_state["_new_token"]

    app = visit()
    button(app, "Create a new workspace").click().run()
    sign_in(app, "vi")
    assert "can't create workspaces" in app.warning[0].value
    assert "workspace_token" not in app.session_state
    assert "Create a new workspace" not in labels(app)


def test_guest_cannot_open_a_workspace_that_does_not_exist(workspace, accounts):
    workspace()
    accounts(ada="admin")
    app = open_workspace(visit(), "1" * len(TOKEN))
    assert "No workspace has this token" in app.error[0].value
    assert "workspace_token" not in app.session_state


def test_empty_workspace_offers_a_guest_to_sign_in(workspace, accounts):
    workspace(chunks=False)
    accounts(ada="admin")
    app = open_workspace(visit())
    assert "Add documents" not in labels(app)
    button(app, "Sign in to add documents").click().run()
    assert "Add documents" in labels(sign_in(app, "ada"))


def test_changed_accounts_apply_to_people_already_signed_in(workspace, accounts):
    workspace()
    accounts(mo="member")
    app = sign_in(open_workspace(visit()), "mo")
    assert "Add documents" in labels(app)
    accounts(mo="viewer")
    assert not labels(app.run()) & CHANGES
    accounts(someone="member")
    assert labels(app.run()) == {"Open workspace", "Create a new workspace"}


def test_too_many_wrong_passwords(workspace, accounts):
    workspace()
    accounts(ada="admin")
    app = open_workspace(visit())
    for _ in range(auth.MAX_ATTEMPTS):
        sign_in(app, "ada", "nope")
    sign_in(app, "ada")
    assert "Too many tries" in app.error[0].value and not labels(app) & CHANGES


def test_server_stays_closed_without_accounts(workspace, monkeypatch):
    monkeypatch.setenv("REQUIRE_LOGIN", "1")
    app = workspace()
    assert "not set up yet" in app.error[0].value and not app.button
    monkeypatch.setenv("APP_USERS", "ada:boss:secret-hash")
    app.run()
    assert "not set up correctly" in app.error[0].value and not app.button
    assert "ada" not in app.error[0].value


def test_themes_define_the_same_readable_colours():
    from ui import _TOKENS

    def luminance(value):
        parts = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    def contrast(a, b):
        light, dark = sorted((luminance(a), luminance(b)), reverse=True)
        return (light + 0.05) / (dark + 0.05)

    themes = {name: dict(re.findall(r"--([\w-]+): (#\w{6})", css)) for name, css in _TOKENS.items()}
    assert themes["Dark"].keys() == themes["Light"].keys()
    for name, t in themes.items():
        for text in ("text", "muted", "faint", "accent"):
            for surface in ("bg", "surface"):
                assert contrast(t[text], t[surface]) >= 4.5, (name, text, surface)
        assert contrast(t["accent"], t["accent-soft"]) >= 4.5, name
        assert contrast(t["danger"], t["danger-soft"]) >= 4.5, name
        assert contrast(t["warn"], t["warn-soft"]) >= 4.5, name
        assert contrast("#FFFFFF", t["primary"]) >= 4.5, name
