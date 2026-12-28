"""Who gets in, what they may do, and what they see."""

import re

import pytest
from starlette.routing import Route

import auth
import here
import sharing
import staying
import storage
from helpers import (
    HASH, PASSWORD, account, as_user, button, chats, field, files, labels, press,
    sign_in, space, upload, use_local_model, visit, with_token,
)

EDITS = {"Add documents", "Add web pages", "Build embeddings", "Share"}
MANAGES = {"Settings", "Delete all documents"}
SUMMARY = "Summarize the documents"


@pytest.fixture
def team():
    """Ada owns it, Ed edits, Vi views, Max is a stranger."""
    account("Ada", "admin")
    ws, token = space("ada")
    for name, role in (("Ed", "editor"), ("Vi", "viewer")):
        account(name, "viewer")
        storage.accept_invite(storage.create_invite(ws, role, "Ada"), name)
    account("Max")
    return ws, token


def rights(app):
    return labels(app) & (EDITS | MANAGES)


# --- access ------------------------------------------------------------------

def test_each_role_gets_its_buttons(team):
    ws, token = team
    assert rights(as_user("Ada", ws)) == EDITS | MANAGES
    assert rights(as_user("Ed", ws)) == EDITS
    for app in (as_user("Vi", ws), with_token(ws, token), as_user("Max", ws, workspace_token=token)):
        assert not app.exception and rights(app) == set() and app.chat_input
        assert not [b for b in app.button if b.label.startswith("Delete")]


def test_no_way_in_without_a_right(team):
    ws, token = team
    for app in (
        visit(workspace_id=ws), as_user("Max", ws), with_token(ws, "1" * 20),
        visit(workspace_id=ws, auth_user={"username": "Ada", "proof": "wrong"}),
        visit(workspace_id=ws, auth_user={"username": "nobody", "proof": ""}),
    ):
        assert not app.exception and not app.chat_input and "Open workspace" in labels(app)


def test_no_accounts_yet_still_needs_the_token():
    ws, token = space()
    assert not visit(workspace_id=ws).chat_input
    assert not with_token(ws, "1" * 20).chat_input
    assert with_token(ws, token).chat_input


def test_rights_change_while_the_window_is_open(team):
    ws, token = team
    ed = as_user("Ed", ws)
    storage.set_member(ws, "ed", "viewer", "Ada")
    assert rights(ed.run()) == set() and ed.chat_input
    storage.set_member(ws, "ed", None, "Ada")
    ed.run()
    assert not ed.chat_input and "no longer have access" in ed.warning[0].value


def test_open_dialog_checks_rights_again(team):
    ws, _token = team
    ed = as_user("Ed", ws)
    ed.button(key="delete_file_guide.txt").click().run()
    storage.set_member(ws, "ed", "viewer", "Ada")
    press(ed, "Delete file") if "Delete file" in labels(ed) else None
    assert files(ws) == ["guide.txt"]


def test_token_can_be_turned_off_and_replaced(team):
    ws, token = team
    guest = with_token(ws, token)
    storage.set_link(ws, False, "Ada")
    assert not guest.run().chat_input
    guest.text_input[0].set_value(token)
    press(guest, "Open workspace")
    assert "only for invited people" in guest.error[0].value
    assert as_user("Vi", ws).chat_input  # invited people don't need it
    storage.set_link(ws, True, "Ada")
    storage.replace_token(ws, "Ada")
    guest.text_input[0].set_value(token)
    press(guest, "Open workspace")
    assert "No workspace has this token" in guest.error[0].value


def test_my_workspaces(team):
    ws, _token = team
    other, _ = space("max", name="Private")
    app = as_user("Ed")
    assert "Team · editor" in labels(app) and not any("Private" in label for label in labels(app))
    press(app, "Team · editor")
    assert app.chat_input


def test_imported_workspace_goes_to_the_admin(team):
    ws, token = space(name="Imported")
    app = as_user("Max")
    app.text_input[0].set_value(token)
    press(app, "Open workspace")
    assert storage.role_of(ws, "max") == "editor"
    app = as_user("Ada")
    app.text_input[0].set_value(token)
    press(app, "Open workspace")
    assert storage.role_of(ws, "ada") == "owner"
    stranger = as_user("Vi")
    stranger.text_input[0].set_value(token)
    press(stranger, "Open workspace")
    assert storage.role_of(ws, "vi") is None and stranger.chat_input  # a guest


# --- guests and signing in ---------------------------------------------------

def test_guest_asks_with_a_name(team, answers):
    ws, token = team
    app = use_local_model(with_token(ws, token))
    field(app.text_input, "Your name").set_value(" Gus <b> ").run()
    press(app, SUMMARY)
    assert not app.exception and len(chats(ws)) == 1
    shown = "".join(m.value for m in app.main.markdown)
    assert "Gus &lt;b&gt; (guest) ·" in shown and "<b> (guest)" not in shown
    assert not [b for b in app.button if b.label.startswith("Delete")]
    assert "History" not in labels(app)


def test_signing_in_keeps_the_place(team, answers):
    ws, token = team
    app = use_local_model(with_token(ws, token))
    press(app, SUMMARY)
    press(app, "Sign in to make changes")
    sign_in(app, "ed", "nope")
    assert "Wrong username or password" in app.error[0].value
    sign_in(app, "ed")
    assert rights(app) == EDITS and app.main.chat_message
    assert field(app.selectbox, "Provider").value == "Ollama (local)"


def test_sign_out_leaves_nothing_for_the_next_person(team):
    ws, token = team
    app = as_user("Ada", ws, workspace_token=token)
    field(app.selectbox, "Provider").select("OpenAI").run()
    field(app.text_input, "API key").set_value("ada-key").run()
    press(app, "Sign out")
    assert "workspace_id" not in app.session_state and "auth_user" not in app.session_state
    app.text_input[0].set_value(token)
    press(app, "Open workspace")
    field(app.selectbox, "Provider").select("OpenAI").run()
    assert rights(app) == set() and field(app.text_input, "API key").value == ""


def test_creating_a_workspace_needs_the_right_account(team):
    app = visit()
    press(app, "Create a new workspace")
    sign_in(app, "max")
    field(app.text_input, "Name").set_value("Max's own")
    press(app, "Create workspace")
    assert not app.exception and "Share" in labels(app)
    [(ws, name, role)] = storage.my_workspaces("max")
    assert (name, role) == ("Max's own", "owner")
    assert (storage.workspace(ws).chat_days, storage.workspace(ws).doc_days) == (1.25, 1.25)

    storage.save_sign_up_rules(storage.SignUp(on=False))
    app = visit()
    press(app, "Create a new workspace")
    assert "need an invitation" in "".join(m.value for m in app.markdown)
    sign_in(app, "vi")
    assert "can't create workspaces" in app.warning[0].value
    assert "Create a new workspace" not in labels(app)


def test_too_many_wrong_passwords(team):
    app = visit()
    press(app, "Sign in to see your workspaces")
    for _ in range(auth.MAX_ATTEMPTS):
        sign_in(app, "ada", "nope")
    sign_in(app, "ada")
    assert "Too many tries" in app.error[0].value and "Sign out" not in labels(app)


def test_changing_the_password_signs_other_windows_out(team):
    ws, _token = team
    app, other = as_user("Ed", ws), as_user("Ed", ws)
    press(app, "Change password")
    field(app.text_input, "Current password").set_value(PASSWORD)
    for label in ("New password", "New password again"):
        field(app.text_input, label).set_value("another long one")
    button(app, "Change password")
    next(b for b in app.button if b.label == "Change password" and b.form_id).click().run()
    assert not app.exception and "Sign out" in labels(app.run())
    assert "Sign out" not in labels(other.run())
    assert auth.authenticate(sharing.all_accounts(), "ed", "another long one")


def test_server_stays_closed_without_accounts(monkeypatch):
    ws, token = space()
    monkeypatch.setenv("REQUIRE_LOGIN", "1")
    monkeypatch.setenv("DATA_KEY", storage.KEY_PATH.read_text())
    app = with_token(ws, token)
    assert "not set up yet" in app.error[0].value and not app.button
    monkeypatch.setenv("APP_USERS", "ada:boss:secret-hash")
    app.run()
    assert "not set up correctly" in app.error[0].value and "ada" not in app.error[0].value
    monkeypatch.setenv("APP_USERS", f"ada:admin:{HASH}")
    storage._stores.clear()
    monkeypatch.delenv("DATA_KEY")
    app.run()
    assert "DATA_KEY" in app.error[0].value and not app.button


def test_settings_accounts_win_over_made_ones(team, monkeypatch):
    other = auth.hash_password("from the settings", iterations=1000)
    monkeypatch.setenv("APP_USERS", f"ADA:viewer:{other}")
    assert auth.authenticate(sharing.all_accounts(), "ada", PASSWORD) is None
    assert auth.authenticate(sharing.all_accounts(), "ada", "from the settings").role == "viewer"


# --- inviting ----------------------------------------------------------------

def invite_link(app):
    return next(c.value for c in app.code if "invite=" in c.value)


def open_invitation(link):
    app = visit()
    app.query_params["invite"] = re.search(r"invite=(.+)", link).group(1)
    return app.run()


def test_invite_a_new_person(team):
    ws, _token = team
    ada = as_user("Ada", ws)
    press(ada, "Share")
    field(ada.selectbox, "They can be").select("editor").run()
    press(ada, "Create invitation link")
    assert not ada.exception
    link = invite_link(ada)

    app = open_invitation(link)
    assert any("Ada invited you as editor" in m.value for m in app.main.markdown)
    name, first, second = (field(app.text_input, label) for label in (
        "Choose a username", "Choose a password", "Same password again"))
    for wrong, problem in (
        (("new person", "long enough pw", "long enough pw"), "letters, numbers"),
        (("nina", "short", "short"), "at least 12"),
        (("nina", "long enough pw", "long enough pv"), "different"),
        (("ADA", "long enough pw", "long enough pw"), "taken"),
    ):
        for box, value in zip((name, first, second), wrong):
            field(app.text_input, box.label).set_value(value)
        press(app, "Create account and join")
        assert problem in app.error[0].value
    for label, value in (("Choose a username", "Nina"), ("Choose a password", "long enough pw"),
                         ("Same password again", "long enough pw")):
        field(app.text_input, label).set_value(value)
    press(app, "Create account and join")
    assert not app.exception and rights(app) == EDITS
    assert "invite" not in app.query_params
    assert storage.role_of(ws, "nina") == "editor"
    assert "work any more" in "".join(
        m.value for m in open_invitation(link).main.markdown)


def test_invite_someone_with_an_account(team):
    ws, _token = team
    code = storage.create_invite(ws, "viewer", "Ada", uses=10)
    app = open_invitation(f"/?invite={code}")
    sign_in(app, "max")
    assert app.chat_input and storage.role_of(ws, "max") == "viewer"
    account("Zoe")
    app = as_user("Zoe")
    app.query_params["invite"] = code
    press(app.run(), "Join workspace")
    assert app.chat_input and storage.role_of(ws, "zoe") == "viewer"


def test_change_and_remove_people(team):
    ws, _token = team
    app = as_user("Ada", ws)
    press(app, "Share")
    field(app.selectbox, "Vi").select("editor").run()
    assert not app.exception and storage.role_of(ws, "vi") == "editor"
    field(app.selectbox, "Vi").select("Remove").run()
    assert storage.role_of(ws, "vi") is None
    assert "still read this workspace" in app.warning[0].value
    field(app.selectbox, r"Ada \(you\)").select("viewer").run()
    assert "needs an owner" in app.error[0].value and storage.role_of(ws, "ada") == "owner"


def test_editor_sees_people_but_changes_nobody(team):
    ws, _token = team
    app = as_user("Ed", ws)
    press(app, "Share")
    assert any("Vi · viewer" in m.value for m in app.markdown)
    assert not {"Create invitation link", "Make a new token"} & labels(app)


def test_start_sharing_from_an_app_without_accounts():
    ws, token = space()
    app = with_token(ws, token)
    press(app, "Share")
    for label, value in (("Choose a username", "Ada"), ("Choose a password", PASSWORD),
                         ("Same password again", PASSWORD)):
        field(app.text_input, label).set_value(value)
    press(app, "Create my account")
    assert not app.exception and storage.role_of(ws, "ada") == "owner"
    assert rights(app) == (EDITS | MANAGES) - {"Build embeddings"}  # private mode is on
    assert rights(with_token(ws, token)) == set()  # others now need an account to change things


# --- settings and history ----------------------------------------------------

def test_settings(team, clock):
    ws, _token = team
    storage.set_timers(ws, 30, 30, "Ada")
    storage.add_message(ws, "old", {"role": "user", "content": "old question"})
    clock.days = 10
    app = as_user("Ada", ws)
    press(app, "Settings")
    field(app.text_input, "Name").set_value("New name").run()
    field(app.selectbox, "Clear chats").select(7).run()
    assert button(app, "Save").disabled  # it would delete a chat now
    app.checkbox[-1].check().run()
    field(app.selectbox, "Clear documents").select(sharing.NEVER).run()
    press(app, "Save")
    assert not app.exception
    saved = storage.workspace(ws)
    assert (saved.name, saved.chat_days, saved.doc_days) == ("New name", 7, None)
    assert storage.chats(ws) == [] and files(ws)


def test_delete_workspace(team):
    ws, _token = team
    app = as_user("Ada", ws)
    press(app, "Settings")
    app.toggle[-1].set_value(True).run()
    press(app, "Delete workspace")
    assert storage.workspace(ws) is None and "was deleted" in app.warning[0].value


def test_everyone_is_told_when_things_clear(team):
    ws, token = team
    app = with_token(ws, token)
    captions = " ".join(c.value for c in app.sidebar.caption)
    assert f"Clears on {sharing.when(storage.workspace(ws).docs_clear_at)}" in captions


def test_expired_documents_are_never_shown(team, clock):
    ws, _token = team
    clock.days = 31
    app = as_user("Vi", ws)
    assert files(ws) == [] and not app.chat_input


def test_history(team):
    ws, _token = team
    upload(as_user("Ed", ws), "notes.txt", b"text")
    app = as_user("Vi", ws)
    press(app, "History")
    assert not app.exception
    assert ("Ed", "added notes.txt") in [(by, text) for _at, by, text in storage.events(ws)]


# --- who is here -------------------------------------------------------------

def test_who_is_online(monkeypatch):
    moment = [100.0]
    monkeypatch.setattr(sharing.time, "monotonic", lambda: moment[0])
    assert sharing.check_in("w", "1", "Ada") == []
    assert sharing.check_in("w", "2", "Ben") == ["Ada"]
    assert sharing.check_in("other", "3", "Cy") == []
    moment[0] += sharing.ONLINE_SECONDS + 1
    assert sharing.check_in("w", "2", "Ben") == []
    line = sharing._online_line
    assert line([], "Ada") == line(["Ada"], "Ada") == "Only you are here now"
    assert line(["Ben", "Guest", "Guest"], "Ada") == "Here now: you, Ben, 2 guests"
    assert line([""], "") == "Here now: you, 1 other window"
    assert line(list("ABCDEF"), "Z").endswith("D and 2 more")


def test_what_makes_a_window_redraw(monkeypatch):
    monkeypatch.setattr(sharing.time, "monotonic", lambda: 100.0)
    redraw, seen = sharing._should_redraw, (1, 1, 1)
    assert not redraw(seen, seen, 0)
    assert redraw(None, seen, 100) and redraw((2, 1, 1), seen, 100) and redraw((1, 2, 1), seen, 100)
    assert not redraw((1, 1, 2), seen, 95)  # someone's new chat can wait a little
    assert redraw((1, 1, 2), seen, 80)


def test_live_updates_wait_while_a_dialog_is_open(team):
    ws, _token = team
    app = as_user("Ada", ws)
    assert not app.session_state["_dialog_open"]
    press(app, "Share")
    press(app, "Create invitation link")
    assert app.session_state["_dialog_open"] and invite_link(app)
    app.run()
    assert not app.session_state["_dialog_open"]


# --- staying signed in -------------------------------------------------------

@pytest.fixture
def server(monkeypatch):
    """The web server's cookie address, called as a browser would."""
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    import server as module
    monkeypatch.setattr(here, "available", False)  # its own tests are in test_here.py

    monkeypatch.setattr(staying, "available", True)
    return TestClient(Starlette(routes=[Route("/session", module.session, methods=["POST"])]),
                      base_url="https://docuask.test")


def returning(monkeypatch, cookie, **query):
    """A browser that comes back with its cookie."""
    monkeypatch.setattr(staying, "token", lambda: cookie)
    app = visit_with(**query)
    monkeypatch.setattr(staying, "token", lambda: "")
    return app


def visit_with(**query):
    app = visit()
    fresh = type(app).from_file(app._script_path, default_timeout=20)
    for name, value in query.items():
        fresh.query_params[name] = value
    return fresh.run()


def sign_in_and_stay(server, ws):
    app = visit()
    press(app, "Sign in to see your workspaces")
    app.checkbox[0].check()
    sign_in(app, "ed")
    code = app.session_state["_cookie_code"]
    reply = server.post("/session", content=code, headers={"X-DocuAsk": "1"})
    press(app, "Team · editor")
    return app, code, reply


def test_stay_signed_in(team, server, monkeypatch):
    ws, _token = team
    app, code, reply = sign_in_and_stay(server, ws)
    header = reply.headers["set-cookie"]
    assert reply.status_code == 204
    for part in ("HttpOnly", "Secure", "SameSite=lax", "Max-Age=1209600"):
        assert part in header
    cookie = reply.cookies[staying.COOKIE]

    assert ws in app.query_params["w"]
    back = returning(monkeypatch, cookie, w=ws)
    assert not back.exception and rights(back) == EDITS  # signed in, same workspace
    assert returning(monkeypatch, "wrong", w=ws).chat_input == []

    press(back, "Sign out")
    assert "w" not in back.query_params
    assert not returning(monkeypatch, cookie, w=ws).chat_input  # ended on the server too


def test_cookie_ends_with_the_password_and_the_account(team, server, monkeypatch):
    ws, _token = team
    cookie = sign_in_and_stay(server, ws)[2].cookies[staying.COOKIE]
    new = auth.User("Ed", auth.hash_password("another long one", iterations=1000), "member")
    storage.save_account(new, new=False)
    assert not returning(monkeypatch, cookie, w=ws).chat_input


def test_cookie_address_cannot_be_misused(team, server):
    ws, _token = team
    _app, code, _reply = sign_in_and_stay(server, ws)
    again = server.post("/session", content=code, headers={"X-DocuAsk": "1"})
    assert again.status_code == 403  # a code works once
    fresh = staying.one_time_code("token")
    assert server.post("/session", content=fresh).status_code == 403  # as another site would
    assert server.get("/session").status_code == 405
    assert server.post("/session", content="x" * 10**6, headers={"X-DocuAsk": "1"}).status_code == 403


def test_not_ticked_means_no_cookie(team, server):
    app = visit()
    press(app, "Sign in to see your workspaces")
    sign_in(app, "ed")
    assert "_cookie_code" not in app.session_state


def test_address_of_a_workspace_gives_no_rights(team, monkeypatch):
    ws, _token = team
    assert not visit_with(w=ws).chat_input
    token = storage.start_session("Max", HASH[-16:], 60)
    assert not returning(monkeypatch, token, w=ws).chat_input


# --- backup ------------------------------------------------------------------

def test_only_admins_reach_the_backup(team):
    ws, token = team
    assert "Backup" in labels(as_user("Ada", ws))
    for app in (as_user("Ed", ws), as_user("Max"), with_token(ws, token)):
        assert "Backup" not in labels(app)


def test_backup_restore_and_old_copies_on_screen(team):
    ws, _token = team
    folder = storage.DATA_DIR / "old"
    folder.mkdir()
    (folder / "rag_store_x.json").write_text("{}")
    app = as_user("Ada", ws)
    press(app, "Backup")
    press(app, "Make a backup")
    assert not app.exception and app.get("download_button")
    saved = storage.backup()
    storage.remove_file(ws, "guide.txt", "Ada")

    field(app.toggle, "Delete old copies without encryption").set_value(True).run()
    assert button(app, "Delete old copies").disabled
    field(app.checkbox, "I opened my workspaces and everything is there").check().run()
    press(app, "Delete old copies")
    assert storage.old_copies() == [] and not app.exception

    press(app, "Backup")
    field(app.toggle, "Restore a backup").set_value(True).run()
    app.file_uploader[-1].upload("wrong.db", b"nonsense", "application/octet-stream").run()
    assert button(app, "Restore").disabled
    field(app.checkbox, "Yes, replace everything").check().run()
    press(app, "Restore")
    assert "not a DocuAsk backup" in app.error[0].value and files(ws) == []
    storage.restore(saved)
    assert files(ws) == ["guide.txt"]


# --- storage and limits ------------------------------------------------------

def test_upload_over_the_limit_is_explained(team):
    ws, _token = team
    storage.set_page_limit(ws, 2)
    app = as_user("Ed", ws)
    assert any("1 of 2 pages used" in c.value for c in app.sidebar.caption)
    upload(app, "long.txt", b"word " * 1000)
    assert files(ws) == ["guide.txt"]
    message = app.error[0].value.replace("\\", "")
    assert "long.txt: not added" in message and "1 of its 2 pages in use" in message
    upload(app, "short.txt", b"word " * 10)
    assert files(ws) == ["guide.txt", "short.txt"]


def test_no_limit_without_accounts():
    ws, token = space()
    storage.set_default_page_limit(100)
    storage.set_page_limit(ws, 1)
    app = with_token(ws, token)
    assert not any("pages used" in c.value for c in app.sidebar.caption)
    upload(app, "long.txt", b"word " * 1000)
    assert files(ws) == ["guide.txt", "long.txt"]


def test_full_server_is_explained(team, monkeypatch):
    ws, _token = team
    app = as_user("Ed", ws)
    monkeypatch.setattr(storage, "capacity", lambda: 1)
    upload(app, "more.txt", b"text")
    assert "storage is full" in app.error[0].value and files(ws) == ["guide.txt"]


def test_storage_window(team):
    ws, _token = team
    private, _ = space("max", name="Private plans")
    app = as_user("Ada", ws)
    press(app, "Storage")
    assert not app.exception
    shown = str([getattr(p.proto, "text", "") for p in app.get("progress")])
    assert "Documents and chats" in shown and "Team: 1 of 5,000 pages" in shown
    assert "Workspace of Max" in shown and "Private plans" not in shown
    field(app.number_input, "Pages for each workspace").set_value(500).run()
    field(app.toggle, "Give one workspace a different limit").set_value(True).run()
    field(app.selectbox, "Workspace").select_index(0).run()
    field(app.number_input, "Its pages").set_value(9000).run()
    press(app, "Save limits")
    assert not app.exception and storage.default_page_limit() == 500
    assert sorted((storage.page_limit(ws), storage.page_limit(private))) == [500, 9000]


def test_only_admins_see_storage_and_its_warning(team, monkeypatch):
    ws, token = team
    monkeypatch.setattr(storage, "usage", lambda: storage.Usage(80, 100, None))
    ada = as_user("Ada", ws)
    assert "Storage" in labels(ada) and "80% full" in ada.warning[0].value
    for app in (as_user("Ed", ws), with_token(ws, token)):
        assert "Storage" not in labels(app) and not app.warning


def test_links_and_tokens_have_a_visible_copy_button(team):
    ws, _token = team
    app = as_user("Ada", ws)
    press(app, "Share")
    press(app, "Create invitation link")
    shown = " ".join(str(h.proto) for h in app.get("html"))
    assert not app.exception and "Copy link" in shown and "Copy token" in shown
    assert re.search(r"invite=(.+)", invite_link(app)).group(1) in shown
