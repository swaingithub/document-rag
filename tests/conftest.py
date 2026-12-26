import pytest
import sys
from pathlib import Path

# Make the project root importable when pytest runs from anywhere.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture(autouse=True)
def no_accounts(monkeypatch):
    import auth

    monkeypatch.delenv("APP_USERS", raising=False)
    monkeypatch.delenv("REQUIRE_LOGIN", raising=False)
    auth._attempts.clear()
