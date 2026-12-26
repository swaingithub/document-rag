import pytest

import auth


def test_hash_and_verify_password():
    stored = auth.hash_password("correct horse battery staple", iterations=1_000)
    assert stored.startswith("pbkdf2_sha256$1000$")
    assert auth.verify_password("correct horse battery staple", stored)
    assert not auth.verify_password("wrong password", stored)


def test_verify_rejects_malformed_hashes():
    assert not auth.verify_password("x", "not-a-hash")
    assert not auth.verify_password("x", "bcrypt$1000$00$00")
    assert not auth.verify_password("x", "pbkdf2_sha256$NaN$zz$yy")


def _write_users(tmp_path, body: str):
    path = tmp_path / "users.toml"
    path.write_text(body, encoding="utf-8")
    return path


def test_load_users_missing_file_disables_auth(tmp_path):
    assert auth.load_users(tmp_path / "absent.toml") == {}


def test_load_users_roles_and_authenticate(tmp_path):
    alice_hash = auth.hash_password("alice-pw", iterations=1_000)
    bob_hash = auth.hash_password("bob-pw", iterations=1_000)
    path = _write_users(
        tmp_path,
        f'[[users]]\nusername = "alice"\npassword_hash = "{alice_hash}"\nrole = "admin"\n'
        f'[[users]]\nusername = "bob"\npassword_hash = "{bob_hash}"\nrole = "viewer"\n',
    )
    users = auth.load_users(path)
    assert users["alice"].role == "admin"
    assert users["bob"].role == "viewer"
    assert auth.authenticate(users, "alice", "alice-pw").username == "alice"
    assert auth.authenticate(users, "alice", "nope") is None
    assert auth.authenticate(users, "mallory", "alice-pw") is None


def test_load_users_default_role_is_member(tmp_path):
    path = _write_users(
        tmp_path,
        '[[users]]\nusername = "carol"\npassword_hash = "pbkdf2_sha256$1$00$00"\n',
    )
    assert auth.load_users(path)["carol"].role == "member"


def test_load_users_rejects_bad_config(tmp_path):
    bad_role = _write_users(
        tmp_path,
        '[[users]]\nusername = "dave"\npassword_hash = "x"\nrole = "root"\n',
    )
    with pytest.raises(ValueError, match="Invalid role"):
        auth.load_users(bad_role)

    duplicate = _write_users(
        tmp_path,
        '[[users]]\nusername = "dave"\npassword_hash = "x"\n'
        '[[users]]\nusername = "dave"\npassword_hash = "y"\n',
    )
    with pytest.raises(ValueError, match="Duplicate username"):
        auth.load_users(duplicate)


def test_role_permissions():
    rights = {
        auth.OWNER: {"ask", "edit", "manage"}, auth.EDITOR: {"ask", "edit"},
        auth.VIEWER: {"ask"}, auth.GUEST: {"ask"}, None: set(), "admin": set(),
    }
    for role, may in rights.items():
        assert {a for a in ("ask", "edit", "manage", "bogus") if auth.can(role, a)} == may
    assert [auth.may_create(auth.User("x", "", r)) for r in auth.ROLES] == [True, True, False]


def test_names_ignore_case():
    stored = auth.hash_password("right", iterations=1_000)
    users = {"ada": auth.User("Ada", stored, "admin")}
    assert auth.authenticate(users, " ADA ", "right").username == "Ada"
    assert auth.username_problem("ada.b@c") is None
    for wrong in ("", "a", "a b", "a:b", "<b>", "x" * 41):
        assert auth.username_problem(wrong)


def test_accounts_from_the_environment(tmp_path, monkeypatch):
    stored = auth.hash_password("alice-pw", iterations=1_000)
    monkeypatch.setenv("APP_USERS", f"alice:admin:{stored}\n\n bob:viewer:{stored} \n")
    users = auth.load_users(tmp_path / "absent.toml")
    assert {u.username: u.role for u in users.values()} == {"alice": "admin", "bob": "viewer"}
    assert auth.authenticate(users, "alice", "alice-pw").role == "admin"
    for broken in ("alice", "alice:admin", f"alice:boss:{stored}", f"a:admin:{stored}\na:admin:x"):
        monkeypatch.setenv("APP_USERS", broken)
        with pytest.raises(ValueError):
            auth.load_users(tmp_path / "absent.toml")


def test_wrong_passwords_are_limited(monkeypatch):
    users = {"alice": auth.User("alice", auth.hash_password("right", iterations=1_000))}
    clock = [1000.0]
    monkeypatch.setattr(auth.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(auth, "_NO_USER_HASH", users["alice"].password_hash)
    for _ in range(auth.MAX_ATTEMPTS - 1):
        assert auth.sign_in(users, "alice", "wrong") is None
    assert auth.sign_in(users, "alice", "right")  # success clears the count
    for _ in range(auth.MAX_ATTEMPTS):
        assert auth.sign_in(users, " alice ", "wrong") is None
    with pytest.raises(auth.TooManyAttempts) as blocked:
        auth.sign_in(users, "alice", "right")
    assert blocked.value.minutes == 5
    assert auth.sign_in(users, "mallory", "right") is None  # others aren't blocked
    clock[0] += auth.ATTEMPT_WINDOW
    assert auth.sign_in(users, "alice", "right")
    assert not auth._attempts  # old entries don't pile up


def test_account_line_works_and_mistakes_are_asked_again(tmp_path, monkeypatch):
    typed = iter(["", "a:b", "dana", "boss", "admin"])
    hidden = iter(["short", "a long password", "a long passwort", "a long password", "a long password"])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(typed))
    monkeypatch.setattr("getpass.getpass", lambda _prompt: next(hidden))
    monkeypatch.setenv("APP_USERS", auth.ask_account())
    users = auth.load_users(tmp_path / "absent.toml")
    assert auth.authenticate(users, "dana", "a long password").role == "admin"
    assert not list(typed) and not list(hidden)
