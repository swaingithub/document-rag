import json
import subprocess
from types import SimpleNamespace

import pytest

import auth
import online_account


@pytest.fixture
def railway(monkeypatch, tmp_path):
    place = tmp_path / "railway-target.json"
    place.write_text('{"project": "p", "environment": "e", "service": "s"}')
    monkeypatch.setattr(online_account, "TARGET_PATH", place)
    fake = SimpleNamespace(settings={"PORT": "8501"}, fails=False, saved=0, commands=[])

    def run(command, input=None, **_kwargs):
        fake.commands.append(command)
        if fake.fails:
            return SimpleNamespace(returncode=1, stdout="", stderr="secret")
        if "set" in command:
            fake.settings["APP_USERS"], fake.saved = input, fake.saved + 1
        return SimpleNamespace(returncode=0, stdout=json.dumps(fake.settings), stderr="")

    monkeypatch.setattr(subprocess, "run", run)
    return fake


def answer(monkeypatch, name, role, password="a long password"):
    monkeypatch.setattr("builtins.input", lambda prompt: name if "User" in prompt else role)
    monkeypatch.setattr("getpass.getpass", lambda _prompt: password)


def test_add_people_and_change_a_password(railway, monkeypatch, tmp_path, capsys):
    for name, role, password in (
        ("ada", "admin", "a long password"), ("vi", "viewer", "a long password"),
        ("ada", "admin", "another password"),
    ):
        answer(monkeypatch, name, role, password)
        online_account.main()
    monkeypatch.setenv("APP_USERS", railway.settings["APP_USERS"])
    users = auth.load_users(tmp_path / "absent.toml")
    assert set(users) == {"ada", "vi"}
    assert auth.authenticate(users, "ada", "another password")
    assert not auth.authenticate(users, "ada", "a long password")
    # Neither the screen nor the process list shows the hash.
    assert "pbkdf2" not in capsys.readouterr().out + str(railway.commands)


def test_nothing_is_saved_when_railway_fails(railway, monkeypatch):
    answer(monkeypatch, "ada", "admin")
    railway.fails = True
    with pytest.raises(SystemExit, match="railway login") as stopped:
        online_account.main()
    assert railway.saved == 0 and "secret" not in str(stopped.value)


def test_missing_target_is_explained(railway, monkeypatch, tmp_path):
    monkeypatch.setattr(online_account, "TARGET_PATH", tmp_path / "absent.json")
    with pytest.raises(SystemExit, match="absent.json"):
        online_account.main()
    assert not railway.commands
