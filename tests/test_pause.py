"""Forgotten windows, and clearing after hours."""

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

import staying
import storage
from helpers import account, as_user, files, space, visit
from test_guests import open_address


def scripts(app):
    return " ".join(str(h.proto) for h in app.get("html"))


def test_who_is_paused_and_when(monkeypatch):
    assert "docuask-back" not in scripts(visit())
    monkeypatch.setattr(staying, "available", True)
    assert "docuask-back" not in scripts(visit())  # someone's own computer
    account("Ada", "admin")
    ws, _token = space("ada")
    assert '\\"minutes\\": 10,' in scripts(visit()) or '"minutes": 10,' in scripts(visit())
    signed_in = scripts(as_user("Ada", ws))
    assert '\\"minutes\\": 30,' in signed_in or '"minutes": 30,' in signed_in


def test_coming_back_opens_the_same_chat():
    account("Ada", "admin")
    ws, token = space("ada", messages=[{"role": "user", "content": "which chat?"}])
    chat = "0123abcd"
    storage.add_message(ws, chat, {"role": "user", "content": "this chat"})
    app = open_address(guest=token, c=chat)
    assert not app.exception and app.session_state["chat_id"] == chat
    assert "c" not in app.query_params and "guest" in app.query_params
    app = open_address(guest=token, c="<script>")
    assert not app.exception and app.session_state["chat_id"] != "<script>"


def test_paused_page_needs_no_connection():
    import server
    client = TestClient(Starlette(routes=[Route("/paused", server.paused)]))
    reply = client.get("/paused")
    assert reply.status_code == 200 and "Continue" in reply.text
    assert "WebSocket" not in reply.text and "http" not in reply.text.replace("<!doctype", "")


@pytest.mark.parametrize("hours, left", [(29.9, ["guide.txt"]), (30.1, [])])
def test_new_workspaces_clear_after_30_hours(clock, hours, left):
    account("Ada", "admin")
    ws, _token = space("ada", messages=[{"role": "user", "content": "hello"}])
    clock.days = hours / 24
    storage.purge(every=0)
    assert files(ws) == left and len(storage.chats(ws)) == len(left)


def test_other_workspaces_keep_their_own_time(clock):
    account("Ada", "admin")
    ws, _token = space("ada")
    storage.set_timers(ws, 7, 30, "Ada")
    clock.days = 29
    storage.purge(every=0)
    assert files(ws) == ["guide.txt"]
    assert "documents after 30 days" in storage.events(ws)[0][2]
    storage.set_timers(ws, storage.DEFAULT_DAYS, None, "Ada")
    assert "chats after 30 hours, documents never" in storage.events(ws)[0][2]
