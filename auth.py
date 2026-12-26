"""Optional local user accounts and role permissions (stdlib only).

Accounts come from ``.streamlit/users.toml`` (see ``users.toml.example``) and
the ``APP_USERS`` environment variable, one ``name:role:password_hash`` per
line. With no accounts there is no sign-in, unless ``REQUIRE_LOGIN=1`` is set:
then the app stays closed. People open a workspace with its token and may ask
questions as a guest; the app asks them to sign in when they want to do more.
Roles decide what they may do then (create / index / embed / clear).

Make an account with ``python auth.py``. Passwords are hashed with
PBKDF2-HMAC-SHA256.

This is a small local/LAN login, not an identity platform: serve it only
behind HTTPS (or a trusted proxy/VPN) when it leaves your machine.
"""

from __future__ import annotations

import hashlib
import hmac
import math
import os
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

USERS_PATH = Path(__file__).parent / ".streamlit" / "users.toml"
ROLES = ("admin", "member", "viewer")
GUEST = "guest"  # not signed in, on a server that has accounts

# action -> roles allowed besides the no-auth local mode (role is None)
_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "ask": (*ROLES, GUEST),
    "create": ("admin", "member"),  # a new workspace
    "index": ("admin", "member"),
    "embed": ("admin", "member"),
    "clear": ("admin",),
}


@dataclass(frozen=True)
class User:
    username: str
    password_hash: str
    role: str = "member"


def hash_password(password: str, iterations: int = 600_000) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac(
        "sha256", password.encode("utf-8"), salt, iterations, dklen=32
    )
    return f"pbkdf2_sha256${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, iterations, salt_hex, digest_hex = stored.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        expected = bytes.fromhex(digest_hex)
        candidate = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            int(iterations),
            dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(candidate, expected)


def login_required() -> bool:
    """Whether the app must stay closed until accounts are set up."""
    return os.environ.get("REQUIRE_LOGIN", "").strip().lower() in ("1", "true", "yes")


def _entries_from_env() -> list[dict]:
    entries = []
    for line in os.environ.get("APP_USERS", "").splitlines():
        if line.strip():
            name, _, rest = line.strip().partition(":")
            role, _, password_hash = rest.partition(":")
            entries.append({"username": name, "role": role, "password_hash": password_hash})
    return entries


def load_users(path: Path = USERS_PATH) -> dict[str, User]:
    """Every account; {} means none are set up. Malformed settings raise."""
    entries = _entries_from_env()
    if path.exists():
        with path.open("rb") as handle:
            entries += tomllib.load(handle).get("users", [])
    users: dict[str, User] = {}
    for entry in entries:
        username = str(entry.get("username", "")).strip()
        password_hash = str(entry.get("password_hash", "")).strip()
        role = str(entry.get("role", "member")).strip()
        if not username or not password_hash:
            raise ValueError(
                "Invalid user entry: username and password_hash are required."
            )
        if role not in ROLES:
            raise ValueError(
                f"Invalid role {role!r} for user {username!r}: "
                f"use one of {', '.join(ROLES)}."
            )
        if username in users:
            raise ValueError(f"Duplicate username {username!r}.")
        users[username] = User(username, password_hash, role)
    return users


# Checked for unknown names, so they take as long to refuse as real ones.
_NO_USER_HASH = f"pbkdf2_sha256$600000${'00' * 16}${'00' * 32}"


def authenticate(users: dict[str, User], username: str, password: str) -> User | None:
    user = users.get((username or "").strip())
    matches = verify_password(password, user.password_hash if user else _NO_USER_HASH)
    return user if user and matches else None


MAX_ATTEMPTS = 5
ATTEMPT_WINDOW = 300.0  # seconds
_attempts: dict[str, list[float]] = {}
_attempts_lock = threading.Lock()


class TooManyAttempts(Exception):
    def __init__(self, wait: float):
        self.minutes = max(1, math.ceil(wait / 60))
        super().__init__(f"try again in {self.minutes} min")


def sign_in(users: dict[str, User], username: str, password: str) -> User | None:
    """``authenticate`` with a limit on wrong passwords, shared by all visitors."""
    name, now = (username or "").strip()[:100], time.monotonic()
    with _attempts_lock:
        for key in [k for k, times in _attempts.items() if now - times[-1] >= ATTEMPT_WINDOW]:
            del _attempts[key]
        recent = [t for t in _attempts.get(name, []) if now - t < ATTEMPT_WINDOW]
        if len(recent) >= MAX_ATTEMPTS:
            raise TooManyAttempts(ATTEMPT_WINDOW - (now - recent[0]))
        # Counted before checking, so many tries at once can't slip through.
        _attempts[name] = [*recent, now]
    user = authenticate(users, username, password)
    if user:
        with _attempts_lock:
            _attempts.pop(name, None)
    return user


def can(role: str | None, action: str) -> bool:
    """role=None means auth is disabled (trusted local mode): allow all."""
    if role is None:
        return action in _PERMISSIONS
    return role in _PERMISSIONS.get(action, ())


def ask_account() -> str:
    """Ask for a new account in the terminal; returns its ``name:role:hash`` line."""
    import getpass

    while True:
        name = input("Username: ").strip()
        if name and ":" not in name:
            break
        print("  Enter a username without a colon.")
    while True:
        role = input(f"Role ({' / '.join(ROLES)}) [member]: ").strip().lower() or "member"
        if role in ROLES:
            break
        print(f"  Type one of: {', '.join(ROLES)}.")
    while True:
        password = getpass.getpass("Password (at least 12 characters, hidden while you type): ")
        if len(password) < 12:
            print(f"  That was {len(password)} characters. Use at least 12.")
        elif getpass.getpass("Same password again: ") != password:
            print("  The two passwords didn't match. Try again.")
        else:
            break
    return f"{name}:{role}:{hash_password(password)}"


if __name__ == "__main__":
    line = ask_account()
    print("\nAdd this line to APP_USERS on the server:\n")
    print(line)
