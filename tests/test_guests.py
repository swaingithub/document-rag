"""Guest links, and accounts that people make themselves."""

import re

import pytest

import auth
import storage
from helpers import (
    PASSWORD, ROOT, account, as_user, field, labels, press, sign_in, space, visit,
)
from streamlit.testing.v1 import AppTest


@pytest.fixture
def team():
    account("Ada", "admin")
    return space("ada")


def open_address(**query):
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=20)
    for name, value in query.items():
        app.query_params[name] = value
    return app.run()


def make_account(app, name, password=PASSWORD):
    for label, value in (("Choose a username", name), ("Choose a password", password),
                         ("Same password again", password)):
        field(app.text_input, label).set_value(value)
    return press(app, "Create account")


def notes(app):
    return " ".join(e.value for e in [*app.warning, *app.info, *app.error, *app.markdown])


# --- guest links -------------------------------------------------------------

def test_guest_link_opens_without_an_account(team):
    ws, _token = team
    ada = as_user("Ada", ws)
    press(ada, "Share")
    link = next(c.value for c in ada.code if "guest=" in c.value)
    code = re.search(r"guest=(.+)", link).group(1)
    for _ in range(2):  # the second time is a refresh, or another guest
        app = open_address(guest=code)
        assert not app.exception and app.chat_input
        assert code in app.query_params["guest"]
        assert not labels(app) & {"Add documents", "Share", "Settings", "History"}
        assert not [b for b in app.button if b.label.startswith("Delete")]


def test_guest_link_ends(team):
    ws, token = team
    open_window = open_address(guest=token)
    storage.set_link(ws, False, "Ada")
    for app in (open_window.run(), open_window.run(), open_address(guest=token)):
        assert not app.chat_input and "guest" not in app.query_params
    storage.set_link(ws, True, "Ada")
    storage.replace_token(ws, "Ada")
    for wrong in (token, "nonsense", "1" * 20, ""):
        app = open_address(guest=wrong)
        assert not app.exception and not app.chat_input
        assert "Open workspace" in labels(app)
    assert "doesn't work any more" in notes(open_address(guest=token))


def test_guest_link_gives_nothing_without_accounts():
    _ws, token = space()
    app = open_address(guest=token)
    assert not app.exception and not app.chat_input


def test_members_keep_their_role_with_a_guest_link(team):
    ws, token = team
    app = open_address(guest=token)
    press(app, "Sign in to make changes")
    sign_in(app, "ada")
    assert "Share" in labels(app) and app.session_state["workspace_id"] == ws


def test_copied_address_explains_itself(team):
    ws, _token = team
    for address in (ws, "unknown"):  # the same words, whether it exists or not
        app = open_address(w=address)
        assert not app.chat_input and "for a guest link" in notes(app)
    assert "guest link" not in notes(visit())


# --- accounts people make themselves ----------------------------------------

def test_new_person_makes_an_account_and_a_workspace(team):
    app = visit()
    press(app, "Create a new workspace")
    make_account(app, "Nina", "short")
    assert "at least 12" in notes(app)
    make_account(app, "ADA")
    assert "taken" in notes(app)
    make_account(app, "Nina")
    assert not app.exception and storage.accounts()["nina"].role == "viewer"
    field(app.text_input, "Name").set_value("Nina's own")
    press(app, "Create workspace")
    assert not app.exception and "Share" in labels(app)
    [(ws, name, role)] = storage.my_workspaces("nina")
    assert (name, role) == ("Nina's own", "owner")
    assert storage.page_limit(ws) == 1000 and storage.page_limit(team[0]) == 5000
    assert storage.role_of(team[0], "nina") is None

    app = as_user("Nina")
    assert "Create a new workspace" not in labels(app)  # one each
    assert not labels(app) & {"New accounts", "Storage", "Privacy", "Backup"}
    storage.delete_workspace(ws)
    assert "Create a new workspace" in labels(app.run())


def test_someone_with_an_account_signs_in_there(team):
    app = visit()
    press(app, "Create a new workspace")
    sign_in(app, "ada")
    assert not app.exception and "Create workspace" in labels(app)


def test_limits_hold_in_the_database(team):
    rules = storage.sign_up_rules()
    storage.sign_up(auth.User("Nina", "hash", "admin"))
    assert storage.accounts()["nina"].role == "viewer"  # whatever was asked for
    storage.create_workspace("One", "nina", rules)
    with pytest.raises(storage.StorageError, match="1 workspace"):
        storage.create_workspace("Two", "nina", rules)
    with pytest.raises(storage.StorageError, match="taken"):
        storage.sign_up(auth.User("NINA", "hash"))


def test_page_limit_is_never_above_the_usual_one(team):
    storage.set_default_page_limit(100)
    ws, _token = storage.create_workspace("One", "nina", storage.sign_up_rules())
    assert storage.page_limit(ws) == 100


def test_invitations_from_new_accounts_pass_on_no_rights(team):
    """Else someone could invite themselves to an account without limits."""
    storage.sign_up(auth.User("Nina", "hash"))
    ws, _token = storage.create_workspace("One", "nina", storage.sign_up_rules())
    for role in ("editor", "owner"):
        code = storage.create_invite(ws, role, "Nina")
        storage.accept_invite(code, f"new-{role}", auth.User(f"new-{role}", "hash", "viewer"))
        assert storage.accounts()[f"new-{role}"].role == "viewer"
        assert storage.role_of(ws, f"new-{role}") == role
    storage.accept_invite(storage.create_invite(team[0], "editor", "Ada"), "nina")
    assert storage.accounts()["nina"].role == "member"  # an admin's invitation does


def test_invitation_from_an_account_in_the_settings(team, monkeypatch):
    monkeypatch.setenv("APP_USERS", f"Sam:member:{auth.hash_password('x', iterations=1000)}")
    code = storage.create_invite(team[0], "editor", "Sam")
    storage.accept_invite(code, "new", auth.User("new", "hash", "viewer"))
    assert storage.accounts()["new"].role == "member"


def test_new_accounts_stop_at_the_daily_number_and_on_a_full_server(team, clock, monkeypatch):
    monkeypatch.setattr(storage, "SIGN_UPS_A_DAY", 2)  # Ada is one of them
    app = visit()
    press(app, "Create a new workspace")
    storage.sign_up(auth.User("one", "hash"))
    make_account(app, "two")  # the form was open already
    assert "Try again tomorrow" in notes(app) and "two" not in storage.accounts()
    clock.days += 1.1
    storage.sign_up(auth.User("two", "hash"))
    clock.days += 1.1
    monkeypatch.setattr(storage, "usage", lambda: storage.Usage(80, 100, None))
    with pytest.raises(storage.StorageError, match="right now"):
        storage.sign_up(auth.User("three", "hash"))


def test_admin_changes_the_rules(team):
    app = as_user("Ada")
    press(app, "New accounts")
    field(app.number_input, "Workspaces for each new account").set_value(3)
    field(app.number_input, "Pages for each of these workspaces").set_value(200)
    press(app, "Save")
    assert not app.exception and storage.sign_up_rules() == storage.SignUp(True, 3, 200)
    press(app, "New accounts")
    field(app.toggle, "People can create their own account").set_value(False).run()
    press(app, "Save")
    assert not storage.sign_up_rules().on
    with pytest.raises(storage.StorageError, match="invitation"):
        storage.sign_up(auth.User("Nina", "hash"))
    app = visit()
    press(app, "Create a new workspace")
    assert "Create account" not in labels(app) and "Sign in" in labels(app)
