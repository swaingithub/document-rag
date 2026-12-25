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
    assert auth.can("viewer", "ask")
    assert not auth.can("viewer", "index")
    assert not auth.can("viewer", "embed")
    assert not auth.can("viewer", "clear")
    assert auth.can("member", "index") and auth.can("member", "embed")
    assert not auth.can("member", "clear")
    assert auth.can("admin", "clear")
    # No-auth local mode (role=None) allows every known action.
    for action in ("ask", "index", "embed", "clear"):
        assert auth.can(None, action)
    assert not auth.can("admin", "bogus-action")
    assert not auth.can(None, "bogus-action")
