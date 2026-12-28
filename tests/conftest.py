import sys
import time
from pathlib import Path

import pytest

# Make the project root importable when pytest runs from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import auth  # noqa: E402
import here  # noqa: E402
import llm  # noqa: E402
import meaning  # noqa: E402
import private_ai  # noqa: E402
import sharing  # noqa: E402
import staying  # noqa: E402
import storage  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_app(tmp_path, monkeypatch):
    """Every test gets its own empty database and no accounts."""
    monkeypatch.chdir(tmp_path)
    for name in ("APP_USERS", "REQUIRE_LOGIN", "DATA_KEY"):
        monkeypatch.delenv(name, raising=False)
    for preset in llm.PROVIDERS.values():
        monkeypatch.delenv(preset["env"], raising=False)
    monkeypatch.setattr(auth, "USERS_PATH", tmp_path / "users.toml")
    monkeypatch.setattr(auth.load_users, "__defaults__", (tmp_path / "users.toml",))
    monkeypatch.setattr(auth, "_NO_USER_HASH", auth.hash_password("x", iterations=1000))
    auth._attempts.clear()
    storage._stores.clear()
    storage._libraries.clear()
    sharing._online.clear()
    staying._codes.clear()
    for part in (staying, private_ai, here):  # importing server.py turns them on
        monkeypatch.setattr(part, "available", False)
    monkeypatch.setattr(meaning, "table", lambda: None)  # its own tests are in test_meaning.py


@pytest.fixture
def clock(monkeypatch):
    """Move the app's clock: ``clock.days += 31``."""
    class Clock:
        days = 0.0

    monkeypatch.setattr(storage, "now", lambda: time.time() + Clock.days * storage.DAY)
    return Clock


@pytest.fixture
def answers(monkeypatch):
    """Answer every question at once; collects what the model was sent."""
    asked = []

    def fake(_key, model, messages, *_args, **_kwargs):
        asked.append(messages[-1]["content"])
        yield "It converts objects [guide.txt, Page 1]."

    monkeypatch.setattr(llm, "generate_answer", fake)
    return asked
