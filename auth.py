"""Optional local user accounts and role permissions (stdlib only).

Auth is disabled unless ``.streamlit/users.toml`` exists (see
``users.toml.example``); with no users file the app runs as a no-login
shared workspace on that one server. Accounts share one workspace: roles gate actions
(ask / index / embed / clear), they do not isolate documents per user.

Generate a password hash with ``python auth.py`` (interactive prompt) and
paste it into users.toml. Passwords are hashed with PBKDF2-HMAC-SHA256.

This is a small local/LAN login, not an identity platform: serve it only
behind HTTPS (or a trusted proxy/VPN) when it leaves your machine.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from dataclasses import dataclass
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

USERS_PATH = Path(__file__).parent / ".streamlit" / "users.toml"
ROLES = ("admin", "member", "viewer")

# action -> roles allowed besides the no-auth local mode (role is None)
_PERMISSIONS: dict[str, tuple[str, ...]] = {
    "ask": ROLES,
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


def load_users(path: Path = USERS_PATH) -> dict[str, User]:
    """Load users.toml; {} means auth disabled. A malformed file raises."""
    if not path.exists():
        return {}
    with path.open("rb") as handle:
        data = tomllib.load(handle)
    users: dict[str, User] = {}
    for entry in data.get("users", []):
        username = str(entry.get("username", "")).strip()
        password_hash = str(entry.get("password_hash", "")).strip()
        role = str(entry.get("role", "member")).strip()
        if not username or not password_hash:
            raise ValueError(
                f"Invalid user entry in {path}: username and password_hash are required."
            )
        if role not in ROLES:
            raise ValueError(
                f"Invalid role {role!r} for user {username!r} in {path}: "
                f"use one of {', '.join(ROLES)}."
            )
        if username in users:
            raise ValueError(f"Duplicate username {username!r} in {path}.")
        users[username] = User(username, password_hash, role)
    return users


def authenticate(users: dict[str, User], username: str, password: str) -> User | None:
    user = users.get((username or "").strip())
    if user is None or not verify_password(password, user.password_hash):
        return None
    return user


def can(role: str | None, action: str) -> bool:
    """role=None means auth is disabled (trusted local mode): allow all."""
    if role is None:
        return action in _PERMISSIONS
    return role in _PERMISSIONS.get(action, ())


if __name__ == "__main__":
    import getpass
    import sys

    entered = sys.argv[1] if len(sys.argv) > 1 else getpass.getpass("Password: ")
    print(hash_password(entered))
