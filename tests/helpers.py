"""Shared by the screen tests."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

import auth
import privacy
import storage
from retrieval import Chunk

ROOT = Path(__file__).resolve().parents[1]
PASSWORD = "a long password"
HASH = auth.hash_password(PASSWORD, iterations=1000)


def account(name, role="member"):
    if storage.read_setting("privacy") is None:  # its own tests are in test_privacy.py
        privacy.save_policy(privacy.Policy(private=False))
    storage.save_account(auth.User(name, HASH, role), new=True)


def space(owner="", *, docs=True, messages=(), name="Team"):
    """A workspace; returns (id, token)."""
    ws, token = storage.create_workspace(name, owner)
    if docs:
        add_file(ws, "guide.txt", "json dumps converts python objects")
    question = None
    for message in messages:
        saved = storage.add_message(
            ws, "main", message, question=question if message["role"] == "assistant" else None)
        question = saved if message["role"] == "user" else None
    return ws, token


def add_file(ws, name, text):
    storage.add_files(ws, [(name, [Chunk(text, name, 1)])], "")


def files(ws):
    return sorted({c.filename for c in storage.library(storage.workspace(ws)).chunks})


def chats(ws):
    return sorted([m["content"] for m in storage.messages(ws, c.id)] for c in storage.chats(ws))


def visit(**state):
    """A new browser window."""
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    for key, value in state.items():
        app.session_state[key] = value
    return app.run()


def as_user(name, ws="", **state):
    user = storage.accounts()[auth.user_key(name)]
    return visit(auth_user={"username": name, "proof": user.password_hash[-16:]},
                 **({"workspace_id": ws} if ws else {}), **state)


def with_token(ws, token, **state):
    return visit(workspace_id=ws, workspace_token=token, **state)


def button(app, label):
    return next(b for b in app.button if b.label == label)


def press(app, label):
    return button(app, label).click().run()


def field(items, label):
    return next(i for i in items if i.label == label)


def labels(app):
    return {b.label for b in app.button}


def sign_in(app, name, password=PASSWORD):
    field(app.text_input, "Username").set_value(name)
    field(app.text_input, "Password").set_value(password)
    return press(app, "Sign in")


def use_local_model(app):
    return field(app.selectbox, "Provider").select("Ollama (local)").run()


def upload(app, name, data=b"x"):
    app.sidebar.file_uploader[0].upload(name, data, "application/octet-stream").run()
    return press(app, "Add documents")
