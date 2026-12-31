"""Workspaces, people, documents and chats in one SQLite database.

Text that people wrote or uploaded is encrypted with ``DATA_KEY`` before it is
stored. Every change is one transaction, so people working at the same moment
never undo each other's work. JSON files from earlier versions are imported
once and kept in ``rag_stores/old``.
"""

from __future__ import annotations

import base64
import ctypes
import gc
import hashlib
import hmac
import json
import os
import re
import secrets
import shutil
import sqlite3
import threading
import time
import zlib
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from functools import cached_property
from datetime import datetime
from pathlib import Path

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from auth import EDITOR, OWNER, User, load_users, login_required, may_create, user_key
from packing import ENOUGH, FileZip, ZippedChunk
from retrieval import BM25Index, Chunk
from telemetry import get_logger

DATA_DIR = Path("./rag_stores")
KEY_PATH = Path("./.streamlit/data.key")
WORKSPACE_TOKEN_CHARS = 20  # hex chars (80 bits of entropy)
PAGE_LIMIT = 5000  # pages of text (about 350 words) a workspace may have
DEFAULT_DAYS = 30 / 24  # new workspaces clear themselves; imported ones don't
DAY = 86400.0
EVENT_DAYS = 90
INVITE_DAYS = 7
REPLACED_DAYS = 7  # what a restore or the zipping replaced is kept this long
BEFORE_ZIP = "before-zip.db"
REUSE_DAYS = 30  # an older answer is written again

now = time.time  # replaced in tests


class StorageError(Exception):
    """A problem to show to the person as it is."""


class Full(StorageError):
    def __init__(self) -> None:
        super().__init__("The server's storage is full. Delete documents that are no longer "
                         "needed, or ask the app's admin.")


class TooLarge(Full):
    def __init__(self) -> None:
        StorageError.__init__(self, "The server has no room for this many pages right now. Add "
                                    "fewer, or try again in a few minutes.")


class Gone(StorageError):
    def __init__(self) -> None:
        super().__init__("This workspace no longer exists.")


class Moved(StorageError):
    def __init__(self) -> None:
        super().__init__("These documents are in an account now. Sign in to open them.")


# ---------------------------------------------------------------------------
# Tokens
# ---------------------------------------------------------------------------

def generate_workspace_token() -> str:
    return secrets.token_hex(WORKSPACE_TOKEN_CHARS // 2)


def normalize_workspace_token(token: str) -> str:
    cleaned = re.sub(r"[\s-]", "", (token or "").strip().lower())
    if not re.fullmatch(rf"[0-9a-f]{{{WORKSPACE_TOKEN_CHARS}}}", cleaned):
        raise ValueError(
            "Invalid workspace token: paste the full token "
            f"({WORKSPACE_TOKEN_CHARS} characters, dashes/spaces ignored) "
            "shown when the workspace was created."
        )
    return cleaned


def hash_token(token: str) -> str:
    """How a token is stored for looking it up. Never the token itself."""
    return hashlib.sha256(normalize_workspace_token(token).encode()).hexdigest()[:32]


def _hash_code(code: str) -> str:
    return hashlib.sha256((code or "").encode()).hexdigest()


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (name TEXT PRIMARY KEY, value BLOB);
CREATE TABLE IF NOT EXISTS accounts (
    key TEXT PRIMARY KEY, name TEXT NOT NULL, password_hash TEXT NOT NULL,
    role TEXT NOT NULL, created REAL NOT NULL);
CREATE TABLE IF NOT EXISTS workspaces (
    id TEXT PRIMARY KEY, token_hash TEXT UNIQUE NOT NULL, token BLOB,
    link_on INTEGER NOT NULL DEFAULT 1, name BLOB NOT NULL, created REAL NOT NULL,
    last_used REAL NOT NULL, chat_days INTEGER, doc_days INTEGER,
    embedding_model TEXT NOT NULL DEFAULT '', theme TEXT NOT NULL DEFAULT 'Dark',
    version INTEGER NOT NULL DEFAULT 1, docs_version INTEGER NOT NULL DEFAULT 1,
    chats_version INTEGER NOT NULL DEFAULT 1);
CREATE TABLE IF NOT EXISTS members (
    workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    account TEXT NOT NULL, role TEXT NOT NULL, PRIMARY KEY (workspace, account));
CREATE TABLE IF NOT EXISTS invites (
    code_hash TEXT PRIMARY KEY,
    workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    role TEXT NOT NULL, by_name TEXT NOT NULL, expires REAL NOT NULL, uses_left INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    name BLOB NOT NULL, added REAL NOT NULL);
CREATE TABLE IF NOT EXISTS passages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    data BLOB NOT NULL, vector BLOB);
CREATE TABLE IF NOT EXISTS chats (
    workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    id TEXT NOT NULL, title BLOB NOT NULL, updated REAL NOT NULL,
    creator TEXT NOT NULL DEFAULT '', version INTEGER NOT NULL DEFAULT 1,
    PRIMARY KEY (workspace, id));
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT, workspace TEXT NOT NULL, chat TEXT NOT NULL,
    question INTEGER, at REAL NOT NULL, visitor TEXT NOT NULL DEFAULT '', data BLOB NOT NULL,
    FOREIGN KEY (workspace, chat) REFERENCES chats(workspace, id) ON DELETE CASCADE);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    workspace TEXT NOT NULL REFERENCES workspaces(id) ON DELETE CASCADE,
    at REAL NOT NULL, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY, account TEXT NOT NULL, proof TEXT NOT NULL, expires REAL NOT NULL);
CREATE TABLE IF NOT EXISTS limits (
    workspace TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE, pages INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS sources (
    file INTEGER PRIMARY KEY REFERENCES files(id) ON DELETE CASCADE, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS drive_files (id_hash TEXT PRIMARY KEY, account TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS questions (
    day TEXT NOT NULL, who TEXT NOT NULL, count INTEGER NOT NULL, PRIMARY KEY (day, who));
CREATE TABLE IF NOT EXISTS protection (
    workspace TEXT PRIMARY KEY REFERENCES workspaces(id) ON DELETE CASCADE, data BLOB NOT NULL);
CREATE TABLE IF NOT EXISTS answered (
    message INTEGER PRIMARY KEY REFERENCES messages(id) ON DELETE CASCADE,
    workspace TEXT NOT NULL, mark TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS spent (
    day TEXT NOT NULL, provider TEXT NOT NULL, model TEXT NOT NULL,
    requests INTEGER NOT NULL, tokens INTEGER NOT NULL, PRIMARY KEY (day, provider, model));
CREATE INDEX IF NOT EXISTS answered_of ON answered(workspace, mark);
CREATE INDEX IF NOT EXISTS files_of ON files(workspace);
CREATE INDEX IF NOT EXISTS passages_of ON passages(file);
CREATE INDEX IF NOT EXISTS messages_of ON messages(workspace, chat);
CREATE INDEX IF NOT EXISTS events_of ON events(workspace);
CREATE INDEX IF NOT EXISTS members_of ON members(account);
"""


def _data_key() -> bytes:
    written = os.environ.get("DATA_KEY", "").strip()
    if not written:
        if login_required():
            # A key kept inside a container would be lost with it, and with
            # the key every document.
            raise StorageError("DATA_KEY is not set on the server.")
        if not KEY_PATH.exists():
            KEY_PATH.parent.mkdir(parents=True, exist_ok=True)
            try:
                handle = os.open(KEY_PATH, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            except FileExistsError:
                pass  # another copy of the app was faster
            else:
                with os.fdopen(handle, "w") as file:
                    file.write(new_data_key())
        written = KEY_PATH.read_text().strip()
    try:
        key = base64.urlsafe_b64decode(written)
    except ValueError:
        key = b""
    if len(key) != 32:
        raise StorageError("DATA_KEY is not a valid key.")
    return key


def new_data_key() -> str:
    return base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()


class _Store:
    """An open database: its path and the key for its texts."""

    def __init__(self, path: Path) -> None:
        self.path = path
        key = _data_key()
        self._aes = AESGCM(key)
        self._mark_key = hmac.digest(key, b"docuask marks", "sha256")
        self.last_purge = 0.0

    def mark(self, value) -> str:
        """The same for equal values, but tells nothing about them without the key."""
        raw = json.dumps(value, ensure_ascii=False).encode()
        return hmac.new(self._mark_key, raw, "sha256").hexdigest()

    def lock(self, value, place: str) -> bytes:
        """Encrypt a value. It can only be read back as belonging to ``place``."""
        raw = value if isinstance(value, bytes) else json.dumps(value, ensure_ascii=False).encode()
        nonce = os.urandom(12)
        return nonce + self._aes.encrypt(nonce, raw, place.encode())

    def open_bytes(self, blob: bytes, place: str) -> bytes:
        return self._aes.decrypt(blob[:12], blob[12:], place.encode())

    def open(self, blob: bytes, place: str):
        return json.loads(self.open_bytes(blob, place))


_stores: dict[str, _Store] = {}
_stores_lock = threading.Lock()


def _store() -> _Store:
    path = (DATA_DIR / "docuask.db").resolve()
    store = _stores.get(str(path))
    if store is None or not path.exists():
        with _stores_lock:
            store = _stores.get(str(path))
            if store is None or not path.exists():
                store = _open_store(path)
                _stores[str(path)] = store
    return store


def _open_store(path: Path) -> _Store:
    path.parent.mkdir(parents=True, exist_ok=True)
    store = _Store(path)
    os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
    with _connection(store) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.executescript(_SCHEMA)
    with _transaction(store) as db:
        check = db.execute("SELECT value FROM meta WHERE name = 'key check'").fetchone()
        if check is None:
            db.execute("INSERT INTO meta VALUES ('key check', ?)", (store.lock("ok", "meta"),))
        else:
            try:
                store.open(check["value"], "meta")
            except InvalidTag:
                raise StorageError(
                    "DATA_KEY is not the key these documents were saved with."
                ) from None
    _import_old_files(store)
    _zip_old_passages(store)
    return store


class _Here(_Store):
    """A workspace of someone without an account.

    Its database exists only in this process's memory. The visitor's browser
    keeps a sealed copy, and nothing of it is ever written to this disk.
    """

    def __init__(self, contents: bytes = b"") -> None:
        super().__init__(Path())
        self.turn = threading.RLock()  # one connection for all windows
        self.code = secrets.token_urlsafe(24)  # where the browser fetches its copy
        self.series = secrets.token_hex(4)
        self.seen = time.monotonic()
        self.closed = False
        self.db = sqlite3.connect(":memory:", isolation_level=None, check_same_thread=False)
        if contents:
            self.db.deserialize(contents)
        self.db.row_factory = sqlite3.Row
        for setting in ("foreign_keys=ON", "secure_delete=ON", "temp_store=MEMORY"):
            self.db.execute(f"PRAGMA {setting}")
        self.db.executescript(_SCHEMA)

    @property
    def version(self) -> str:
        """Changes with every change, so the browser knows when to fetch a copy."""
        return f"{self.series}-{self.db.total_changes}"


_here: dict[str, _Here] = {}  # by workspace
_here_lock = threading.Lock()


def _home(workspace_id: str) -> _Store:
    """The database a workspace is in. Without one: the server's own."""
    here = _here.get(workspace_id) if workspace_id else None
    if here is None:
        return _store()
    here.seen = time.monotonic()
    return here


def _zip_old_passages(store: _Store) -> None:
    """Zip what an earlier version saved, once. Every passage is read back and
    compared before anything is written, and a copy is kept for a week."""
    with _transaction(store, write=False) as db:
        done = db.execute("SELECT 1 FROM meta WHERE name = 'zipped'").fetchone()
        any_passages = db.execute("SELECT 1 FROM passages LIMIT 1").fetchone()
    if done:
        return
    try:
        if any_passages:
            _copy_to(store.path.with_name(BEFORE_ZIP), store)
        with _transaction(store) as db:
            if db.execute("SELECT 1 FROM meta WHERE name = 'zipped'").fetchone():
                return  # another copy of the app was faster
            count = 0
            for file in db.execute("SELECT id, workspace FROM files").fetchall():
                place = f"passage:{file['workspace']}"
                rows = db.execute(
                    "SELECT id, data FROM passages WHERE file = ? ORDER BY id", (file["id"],)
                ).fetchall()
                reader, writer, check = FileZip(), FileZip(), FileZip()
                values = [reader.unpack(store.open_bytes(r["data"], place)) for r in rows]
                blobs = [store.lock(writer.pack(value), place) for value in values]
                if [check.unpack(store.open_bytes(blob, place)) for blob in blobs] != values:
                    raise ValueError("a zipped passage differs")
                db.executemany("UPDATE passages SET data = ? WHERE id = ?",
                               [(blob, r["id"]) for blob, r in zip(blobs, rows)])
                count += len(rows)
            db.execute("INSERT INTO meta VALUES ('zipped', ?)", (store.lock("yes", "meta"),))
    except (ValueError, OSError, sqlite3.Error, zlib.error, InvalidTag, StorageError) as exc:
        # Nothing was changed, and passages of both kinds can be read.
        get_logger().error("passages not zipped: %s %s", type(exc).__name__, exc)
        return
    if not count:
        return
    try:
        with _connection(store) as db:  # give the half-empty pages back
            db.execute("VACUUM")
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    except sqlite3.OperationalError:
        pass  # someone is reading: the space is used again bit by bit
    get_logger().info("zipped and checked passages=%d", count)


@contextmanager
def _connection(store: _Store):
    if isinstance(store, _Here):
        with store.turn:
            if store.closed:
                raise Gone
            yield store.db
        return
    db = sqlite3.connect(store.path, timeout=15, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA secure_delete=ON")  # overwrite what is deleted
        yield db
    finally:
        db.close()


@contextmanager
def _transaction(store: _Store, write: bool = True):
    with _connection(store) as db:
        db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield db
            db.execute("COMMIT")
        except BaseException as exc:
            if db.in_transaction:  # SQLite ends it by itself on some errors
                db.execute("ROLLBACK")
            if isinstance(exc, sqlite3.OperationalError) and "full" in str(exc):
                raise Full from None
            raise


def _reading(workspace_id: str = ""):
    return _transaction(_home(workspace_id), write=False)


def _writing(workspace_id: str = ""):
    return _transaction(_home(workspace_id))


def _changed(db, workspace: str, *, docs: bool = False, chats: bool = False) -> None:
    """Tell the open windows what to redraw. Raises Gone if the workspace was deleted.

    ``chats``: only the list of chats changed.
    """
    done = db.execute(
        "UPDATE workspaces SET version = version + ?, docs_version = docs_version + ?, "
        "chats_version = chats_version + ? WHERE id = ?",
        (int(not chats), int(docs), int(chats), workspace),
    )
    if not done.rowcount:
        raise Gone


def _log(db, workspace: str, by: str, text: str) -> None:
    db.execute(
        "INSERT INTO events (workspace, at, data) VALUES (?, ?, ?)",
        (workspace, now(), _store().lock({"by": by, "text": text}, f"event:{workspace}")),
    )


def _count(number: int, thing: str) -> str:
    return f"{number} {thing}{'' if number == 1 else 's'}"


def span(days: float) -> str:
    """A clearing time in words: "7 days" or "30 hours"."""
    return _count(int(days), "day") if days == int(days) else _count(round(days * 24), "hour")


# ---------------------------------------------------------------------------
# Accounts made in the app (others come from APP_USERS, see auth.py)
# ---------------------------------------------------------------------------

def accounts() -> dict[str, User]:
    with _reading() as db:
        rows = db.execute("SELECT * FROM accounts").fetchall()
    return {r["key"]: User(r["name"], r["password_hash"], r["role"]) for r in rows}


def save_account(user: User, *, new: bool) -> None:
    with _writing() as db:
        if new and db.execute(
            "SELECT 1 FROM accounts WHERE key = ?", (user_key(user.username),)
        ).fetchone():
            raise StorageError("This username is taken. Choose another one.")
        db.execute(
            "INSERT INTO accounts VALUES (?, ?, ?, ?, ?) ON CONFLICT (key) DO UPDATE "
            "SET password_hash = excluded.password_hash, role = excluded.role",
            (user_key(user.username), user.username, user.password_hash, user.role, now()),
        )


@dataclass
class SignUp:
    """What people may do who made their account themselves."""
    on: bool = True
    workspaces: int = 1
    pages: int = 1000  # for each of those workspaces
    trying: bool = True  # whether people may start without an account
    questions: int = 100  # a day with the team's key, for all of them together


SIGN_UPS_A_DAY = 20  # by everyone together, so nobody fills the server with accounts


def sign_up_rules() -> SignUp:
    return SignUp(**(read_setting("sign up") or {}))


def save_sign_up_rules(rules: SignUp) -> None:
    save_setting("sign up", asdict(rules))


def new_accounts() -> int:
    """Accounts made in the last 24 hours."""
    with _reading() as db:
        return db.execute("SELECT COUNT(*) FROM accounts WHERE created > ?",
                          (now() - DAY,)).fetchone()[0]


def sign_up_problem() -> str | None:
    """Why nobody can make an account right now, or None."""
    if not sign_up_rules().on:
        return "New accounts need an invitation."
    if usage().share >= WARN_AT or new_accounts() >= SIGN_UPS_A_DAY:
        return "No new accounts can be made right now. Try again tomorrow."
    return None


def sign_up(user: User) -> None:
    """Save an account someone made without an invitation."""
    problem = sign_up_problem()
    if problem:
        raise StorageError(problem)
    save_account(User(user.username, user.password_hash, "viewer"), new=True)


def start_session(username: str, proof: str, seconds: float) -> str:
    """Keep someone signed in; returns the token for their browser."""
    token = secrets.token_urlsafe(32)
    with _writing() as db:
        db.execute("INSERT INTO sessions VALUES (?, ?, ?, ?)",
                   (_hash_code(token), user_key(username), proof, now() + seconds))
    return token


def find_session(token: str) -> tuple[str, str] | None:
    """(account key, proof) of a session that is still valid."""
    with _reading() as db:
        row = db.execute("SELECT account, proof FROM sessions WHERE token_hash = ? AND expires > ?",
                         (_hash_code(token), now())).fetchone()
    return (row["account"], row["proof"]) if row else None


def end_session(token: str) -> None:
    with _writing() as db:
        db.execute("DELETE FROM sessions WHERE token_hash = ?", (_hash_code(token),))


# ---------------------------------------------------------------------------
# Workspaces and who may use them
# ---------------------------------------------------------------------------

@dataclass
class Workspace:
    id: str
    name: str
    token: str  # "" when nobody has entered it since it was imported
    token_hash: str
    link_on: bool
    chat_days: float | None
    doc_days: float | None
    last_used: float
    version: int
    docs_version: int
    embedding_model: str
    theme: str
    here: bool = False  # only in memory and in the visitor's browser

    @property
    def docs_clear_at(self) -> float | None:
        return None if self.doc_days is None else self.last_used + self.doc_days * DAY


def _read_workspace(row) -> Workspace:
    store = _store()
    return Workspace(
        id=row["id"], name=store.open(row["name"], f"name:{row['id']}"),
        token=store.open(row["token"], f"token:{row['id']}") if row["token"] else "",
        token_hash=row["token_hash"], link_on=bool(row["link_on"]),
        chat_days=row["chat_days"], doc_days=row["doc_days"], last_used=row["last_used"],
        version=row["version"], docs_version=row["docs_version"],
        embedding_model=row["embedding_model"], theme=row["theme"], here=row["id"] in _here,
    )


def owned(username: str) -> int:
    """How many workspaces this account owns."""
    with _reading() as db:
        return _owned(db, username)


_NEW_WORKSPACE = (
    "INSERT INTO workspaces (id, token_hash, token, name, created, last_used, "
    "chat_days, doc_days, theme) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'Light')")


def _one_too_many(rules: SignUp) -> StorageError:
    return StorageError(f"Your account can have {_count(rules.workspaces, 'workspace')}.")


def _owned(db, username: str) -> int:
    return db.execute("SELECT COUNT(*) FROM members WHERE account = ? AND role = ?",
                      (user_key(username), OWNER)).fetchone()[0]


def create_workspace(name: str = "", owner: str = "",
                     rules: SignUp | None = None) -> tuple[str, str]:
    """A new workspace; returns (id, token). ``rules``: the owner's limits, if any."""
    pages = min(rules.pages, default_page_limit()) if rules else None
    store, workspace, token = _store(), secrets.token_hex(8), generate_workspace_token()
    with _writing() as db:
        if rules and _owned(db, owner) >= rules.workspaces:
            raise _one_too_many(rules)
        db.execute(
            _NEW_WORKSPACE,
            (workspace, hash_token(token), store.lock(token, f"token:{workspace}"),
             store.lock(clean_name(name) or "My workspace", f"name:{workspace}"),
             now(), now(), DEFAULT_DAYS, DEFAULT_DAYS),
        )
        if owner:
            db.execute("INSERT INTO members VALUES (?, ?, ?)", (workspace, user_key(owner), OWNER))
        if pages is not None:
            db.execute("INSERT INTO limits VALUES (?, ?)", (workspace, pages))
        _log(db, workspace, owner, "created the workspace")
    return workspace, token


def clean_name(name: str, limit: int = 60) -> str:
    return " ".join((name or "").split())[:limit]


def workspace(workspace_id: str) -> Workspace | None:
    with _reading(workspace_id) as db:
        row = db.execute("SELECT * FROM workspaces WHERE id = ?", (workspace_id,)).fetchone()
    return _read_workspace(row) if row else None


def signal(workspace_id: str, chat_id: str) -> tuple | None:
    """Changes when a window should redraw: (workspace, open chat, list of chats)."""
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT w.version, w.chats_version, c.version AS chat FROM workspaces w "
            "LEFT JOIN chats c ON c.workspace = w.id AND c.id = ? WHERE w.id = ?",
            (chat_id, workspace_id),
        ).fetchone()
    return (row["version"], row["chat"], row["chats_version"]) if row else None


def find_by_token(token: str) -> Workspace | None:
    with _reading() as db:
        row = db.execute(
            "SELECT * FROM workspaces WHERE token_hash = ?", (hash_token(token),)
        ).fetchone()
    return _read_workspace(row) if row else None


def remember_token(workspace_id: str, token: str) -> None:
    """Keep an imported workspace's token, so its owner can see it when sharing."""
    with _writing(workspace_id) as db:
        db.execute(
            "UPDATE workspaces SET token = ? WHERE id = ? AND token_hash = ?",
            (_store().lock(normalize_workspace_token(token), f"token:{workspace_id}"),
             workspace_id, hash_token(token)),
        )


def role_of(workspace_id: str, username: str) -> str | None:
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT role FROM members WHERE workspace = ? AND account = ?",
            (workspace_id, user_key(username)),
        ).fetchone()
    return row["role"] if row else None


def claim(workspace_id: str, username: str, *, as_owner: bool) -> None:
    """Join a workspace from before accounts, or one that has no owner."""
    with _writing(workspace_id) as db:
        if db.execute(
            "SELECT 1 FROM members WHERE workspace = ? AND role = ?", (workspace_id, OWNER)
        ).fetchone():
            return
        role = OWNER if as_owner else EDITOR
        db.execute(
            "INSERT INTO members VALUES (?, ?, ?) ON CONFLICT DO UPDATE SET role = excluded.role",
            (workspace_id, user_key(username), role),
        )
        _changed(db, workspace_id)
        _log(db, workspace_id, username, f"became {role}")


def my_workspaces(username: str) -> list[tuple[str, str, str]]:
    """(id, name, role), most recently used first."""
    with _reading() as db:
        rows = db.execute(
            "SELECT w.id, w.name, m.role FROM members m JOIN workspaces w ON w.id = m.workspace "
            "WHERE m.account = ? ORDER BY w.last_used DESC", (user_key(username),),
        ).fetchall()
    return [(r["id"], _store().open(r["name"], f"name:{r['id']}"), r["role"]) for r in rows]


def members(workspace_id: str) -> list[tuple[str, str]]:
    """(account key, role), owners first."""
    with _reading(workspace_id) as db:
        rows = db.execute(
            "SELECT account, role FROM members WHERE workspace = ? "
            "ORDER BY CASE role WHEN 'owner' THEN 0 WHEN 'editor' THEN 1 ELSE 2 END, account",
            (workspace_id,),
        ).fetchall()
    return [(r["account"], r["role"]) for r in rows]


def set_member(workspace_id: str, account: str, role: str | None, by: str) -> None:
    """Change someone's role, or remove them with ``role=None``."""
    with _writing(workspace_id) as db:
        owners = {r["account"] for r in db.execute(
            "SELECT account FROM members WHERE workspace = ? AND role = ?", (workspace_id, OWNER)
        )}
        if owners == {account} and role != OWNER:
            raise StorageError("A workspace needs an owner. Make someone else an owner first.")
        if role is None:
            db.execute(
                "DELETE FROM members WHERE workspace = ? AND account = ?", (workspace_id, account)
            )
            _log(db, workspace_id, by, f"removed {account}")
        else:
            db.execute(
                "UPDATE members SET role = ? WHERE workspace = ? AND account = ?",
                (role, workspace_id, account),
            )
            _log(db, workspace_id, by, f"made {account} {role}")
        _changed(db, workspace_id)


def rename_workspace(workspace_id: str, name: str, by: str) -> None:
    name = clean_name(name)
    if not name:
        raise StorageError("Enter a name.")
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute("UPDATE workspaces SET name = ? WHERE id = ?",
                   (_store().lock(name, f"name:{workspace_id}"), workspace_id))
        _log(db, workspace_id, by, "renamed the workspace")


def protection(workspace_id: str) -> dict:
    """How the workspace is protected from AI providers, {} by default."""
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT data FROM protection WHERE workspace = ?", (workspace_id,)
        ).fetchone()
    return _store().open(row["data"], f"protection:{workspace_id}") if row else {}


def set_protection(workspace_id: str, data: dict, by: str, what: str) -> None:
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute(
            "INSERT OR REPLACE INTO protection VALUES (?, ?)",
            (workspace_id, _store().lock(data, f"protection:{workspace_id}")),
        )
        _log(db, workspace_id, by, what)


def set_theme(workspace_id: str, theme: str) -> None:
    with _writing(workspace_id) as db:
        db.execute("UPDATE workspaces SET theme = ? WHERE id = ?", (theme, workspace_id))


def set_link(workspace_id: str, on: bool, by: str) -> None:
    """Whether the token opens the workspace for people without an account."""
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute("UPDATE workspaces SET link_on = ? WHERE id = ?", (int(on), workspace_id))
        _log(db, workspace_id, by, f"turned the guest link {'on' if on else 'off'}")


def replace_token(workspace_id: str, by: str) -> str:
    token = generate_workspace_token()
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute(
            "UPDATE workspaces SET token_hash = ?, token = ? WHERE id = ?",
            (hash_token(token), _store().lock(token, f"token:{workspace_id}"), workspace_id),
        )
        _log(db, workspace_id, by, "made a new guest link; the old one stopped working")
    return token


def delete_workspace(workspace_id: str) -> None:
    if workspace_id in _here:
        _close_here(workspace_id)
        return
    with _writing() as db:
        db.execute("DELETE FROM workspaces WHERE id = ?", (workspace_id,))
    _forget_library(workspace_id)
    _empty_journal()


def events(workspace_id: str, limit: int = 100) -> list[tuple[float, str, str]]:
    """(time, who, what), newest first."""
    with _reading(workspace_id) as db:
        rows = db.execute(
            "SELECT at, data FROM events WHERE workspace = ? ORDER BY id DESC LIMIT ?",
            (workspace_id, limit),
        ).fetchall()
    opened = [(r["at"], _store().open(r["data"], f"event:{workspace_id}")) for r in rows]
    return [(at, e["by"], e["text"]) for at, e in opened]


# ---------------------------------------------------------------------------
# Invitations
# ---------------------------------------------------------------------------

@dataclass
class Invite:
    id: str
    workspace: str
    name: str
    role: str
    by: str
    expires: float
    uses_left: int


def create_invite(workspace_id: str, role: str, by: str, uses: int = 1) -> str:
    """Returns the code for the link. Only its hash is stored."""
    code = secrets.token_urlsafe(24)
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute(
            "INSERT INTO invites VALUES (?, ?, ?, ?, ?, ?)",
            (_hash_code(code), workspace_id, role, by, now() + INVITE_DAYS * DAY, uses),
        )
        _log(db, workspace_id, by, f"made an invitation for {_count(uses, role)}")
    return code


def _read_invites(rows) -> list[Invite]:
    return [
        Invite(r["code_hash"], r["workspace"],
               _store().open(r["name"], f"name:{r['workspace']}"), r["role"], r["by_name"],
               r["expires"], r["uses_left"])
        for r in rows
    ]


_INVITES = ("SELECT i.*, w.name FROM invites i JOIN workspaces w ON w.id = i.workspace "
            "WHERE i.expires > ? AND i.uses_left > 0 AND ")


def find_invite(code: str) -> Invite | None:
    with _reading() as db:
        rows = db.execute(_INVITES + "i.code_hash = ?", (now(), _hash_code(code))).fetchall()
    return next(iter(_read_invites(rows)), None)


def invites(workspace_id: str) -> list[Invite]:
    with _reading(workspace_id) as db:
        rows = db.execute(
            _INVITES + "i.workspace = ? ORDER BY i.expires DESC", (now(), workspace_id)
        ).fetchall()
    return _read_invites(rows)


def cancel_invite(workspace_id: str, invite_id: str, by: str) -> None:
    with _writing(workspace_id) as db:
        db.execute(
            "DELETE FROM invites WHERE workspace = ? AND code_hash = ?", (workspace_id, invite_id)
        )
        _changed(db, workspace_id)
        _log(db, workspace_id, by, "cancelled an invitation")


_RANK = {"viewer": 0, EDITOR: 1, OWNER: 2}


def _without_limits(db, username: str) -> bool:
    key = user_key(username)
    user = load_users().get(key)  # the settings win
    if user:
        return may_create(user)
    row = db.execute("SELECT role FROM accounts WHERE key = ?", (key,)).fetchone()
    return row is not None and may_create(User(username, "", row["role"]))


def accept_invite(code: str, username: str, new_account: User | None = None) -> str:
    """Join with an invitation, making the account in the same step if needed.

    Returns the workspace id.
    """
    with _writing() as db:
        rows = db.execute(_INVITES + "i.code_hash = ?", (now(), _hash_code(code))).fetchall()
        if not rows:
            raise StorageError("This invitation was used, cancelled, or is too old. "
                               "Ask for a new one.")
        invite, key = rows[0], user_key(username)
        # Editors and owners may make workspaces of their own without the limits
        # for new accounts, but only when someone without those limits invited them.
        level = "viewer"
        if invite["role"] != "viewer" and _without_limits(db, invite["by_name"]):
            level = "member"
        if new_account is not None:
            if db.execute("SELECT 1 FROM accounts WHERE key = ?", (key,)).fetchone():
                raise StorageError("This username is taken. Choose another one.")
            db.execute("INSERT INTO accounts VALUES (?, ?, ?, ?, ?)",
                       (key, new_account.username, new_account.password_hash, level, now()))
        elif level == "member":
            db.execute(
                "UPDATE accounts SET role = 'member' WHERE key = ? AND role = 'viewer'", (key,)
            )
        workspace_id = invite["workspace"]
        current = db.execute(
            "SELECT role FROM members WHERE workspace = ? AND account = ?", (workspace_id, key)
        ).fetchone()
        if current is None or _RANK[current["role"]] < _RANK[invite["role"]]:
            db.execute(
                "INSERT INTO members VALUES (?, ?, ?) "
                "ON CONFLICT DO UPDATE SET role = excluded.role",
                (workspace_id, key, invite["role"]),
            )
            db.execute("UPDATE invites SET uses_left = uses_left - 1 WHERE code_hash = ?",
                       (_hash_code(code),))
            _changed(db, workspace_id)
            _log(db, workspace_id, username, f"joined as {invite['role']}")
    return workspace_id


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------

@dataclass
class Library:
    """The searchable documents of a workspace. Shared by everyone: never change it."""

    chunks: list[ZippedChunk] = field(default_factory=list)
    index: BM25Index | None = None
    embeddings: np.ndarray | None = None  # only when every passage has one

    extra: int = 0  # bytes that the passages share

    @cached_property
    def size(self) -> int:
        """About how many bytes of memory it takes."""
        size = self.extra + sum(c.zipped_bytes + 230 for c in self.chunks)
        if self.index is not None:
            size += self.index.rows.nbytes + self.index.counts.nbytes
            size += 130 * len(self.index.vocabulary)
        size *= MEMORY_FACTOR
        return int(size) + (self.embeddings.nbytes if self.embeddings is not None else 0)


MEMORY_FACTOR = 3  # measured: with what building the index leaves behind
_libraries: OrderedDict[str, tuple[int, Library]] = OrderedDict()
_libraries_lock = threading.Lock()
_loading: dict[str, threading.Lock] = {}
LIBRARY_MEMORY = 200e6  # bytes for all workspaces kept in memory


def library(space: Workspace) -> Library:
    """The documents, kept in memory once however many people have them open."""
    with _libraries_lock:
        loading = _loading.setdefault(space.id, threading.Lock())
    with loading:
        with _libraries_lock:
            kept = _libraries.get(space.id)
            if kept and kept[0] >= space.docs_version:
                _libraries.move_to_end(space.id)
                return kept[1]
        current, loaded = _load_library(space.id)
        with _libraries_lock:
            _libraries[space.id] = (current, loaded)
            _libraries.move_to_end(space.id)
            # The one just opened always stays, even when it is larger than that.
            while len(_libraries) > 1 and (
                sum(kept.size for _v, kept in _libraries.values()) > LIBRARY_MEMORY
            ):
                _libraries.popitem(last=False)
        return loaded


def _forget_library(workspace_id: str) -> None:
    with _libraries_lock:
        _libraries.pop(workspace_id, None)


def _load_library(workspace_id: str) -> tuple[int, Library]:
    """One passage at a time: only the zipped ones and the index stay in memory."""
    store, place = _store(), f"passage:{workspace_id}"
    names: dict[str, str] = {}
    chunks, vectors = [], []
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT docs_version FROM workspaces WHERE id = ?", (workspace_id,)
        ).fetchone()
        words = _common_words(db, workspace_id)
        for r, value in _read_passages(db, workspace_id, vectors=True):
            chunks.append(ZippedChunk(_chunk_from_dict(value), words, names))
            if r["vector"] is not None and vectors is not None:
                vectors.append(np.frombuffer(store.open_bytes(r["vector"], place), np.float32))
            else:
                vectors = None
    found = Library(chunks, BM25Index.build(chunks) if chunks else None)
    found.extra = len(words) + sum(len(name) + 50 for name in names)
    if vectors:
        found.embeddings = np.stack(vectors)
    return (row["docs_version"] if row else 0), found


def _read_passages(db, workspace_id: str, file_id: int | None = None, vectors: bool = False):
    """(row, contents) of each passage, in the order they were added."""
    store, place = _store(), f"passage:{workspace_id}"
    files: dict[int, FileZip] = {}
    for row in db.execute(
        f"SELECT p.id, p.file, p.data{', p.vector' if vectors else ''} "
        "FROM passages p JOIN files f ON f.id = p.file "
        "WHERE f.workspace = ? AND (? IS NULL OR f.id = ?) ORDER BY p.id",
        (workspace_id, file_id, file_id),
    ):
        reader = files.setdefault(row["file"], FileZip())
        yield row, reader.unpack(store.open_bytes(row["data"], place))


def _common_words(db, workspace_id: str) -> bytes:
    """Text from up to 32 files, to zip this workspace's passages in memory."""
    store, place = _store(), f"passage:{workspace_id}"
    files = [r["id"] for r in db.execute(
        "SELECT id FROM files WHERE workspace = ? ORDER BY id", (workspace_id,))]
    chosen = files[::max(1, -(-len(files) // 32))]
    texts, share = [], ENOUGH // max(1, len(chosen))
    for file_id in chosen:
        reader, size = FileZip(), 0
        for row in db.execute(
            "SELECT data FROM passages WHERE file = ? ORDER BY id LIMIT 64", (file_id,)
        ):
            text = reader.unpack(store.open_bytes(row["data"], place))["text"].encode()
            texts.append(text[:share - size])
            size += len(text)
            if size >= share:
                break
    return b"\n".join(texts)


def _file_ids(db, workspace_id: str) -> dict[str, int]:
    return {
        _store().open(r["name"], f"file:{workspace_id}"): r["id"]
        for r in db.execute("SELECT id, name FROM files WHERE workspace = ?", (workspace_id,))
    }


def files_added(workspace_id: str) -> dict[str, float]:
    """When each file was added: a web page is as old as that."""
    with _reading(workspace_id) as db:
        return {_store().open(r["name"], f"file:{workspace_id}"): r["added"] for r in db.execute(
            "SELECT name, added FROM files WHERE workspace = ?", (workspace_id,))}


def _passages(db, workspace_id: str, file_id: int | None = None) -> list[Chunk]:
    return [_chunk_from_dict(value) for _row, value in _read_passages(db, workspace_id, file_id)]


def _add_passages(db, workspace_id: str, ids: dict[str, int], chunks: list[Chunk]) -> None:
    store, place = _store(), f"passage:{workspace_id}"
    zips: dict[str, FileZip] = {}
    for chunk in chunks:
        name = chunk.filename
        if name not in ids:
            ids[name] = db.execute(
                "INSERT INTO files (workspace, name, added) VALUES (?, ?, ?)",
                (workspace_id, store.lock(name, f"file:{workspace_id}"), now()),
            ).lastrowid
            zips[name] = FileZip()
        elif name not in zips:  # go on after the passages the file already has
            zips[name] = FileZip()
            for row in db.execute(
                "SELECT data FROM passages WHERE file = ? ORDER BY id", (ids[name],)
            ):
                zips[name].unpack(store.open_bytes(row["data"], place))
                if zips[name].full:
                    break
        db.execute(
            "INSERT INTO passages (file, data) VALUES (?, ?)",
            (ids[name], store.lock(zips[name].pack(_chunk_to_dict(chunk)), place)),
        )


def _names(names: list[str]) -> str:
    more = len(names) - 3
    return ", ".join(names[:3]) + (f" and {more} more" if more > 0 else "")


def _room(db, workspace_id: str, limit: int | None) -> float:
    """How many more pages fit into the workspace."""
    if limit is None:
        return float("inf")
    used = db.execute(
        "SELECT COUNT(*) FROM passages p JOIN files f ON f.id = p.file WHERE f.workspace = ?",
        (workspace_id,),
    ).fetchone()[0]
    return limit - used


def _pages(db) -> int:
    return db.execute("SELECT COUNT(*) FROM passages").fetchone()[0]


def _check_storage(db, workspace_id: str) -> None:
    """Raises Full, which undoes the change, when the server has no space for it."""
    if workspace_id in _here:
        if _pages(db) * PAGE_MEMORY > free_memory():
            raise TooLarge
    elif _used_bytes(db) > capacity():
        raise Full


def add_files(
    workspace_id: str, read: list[tuple[str, list[Chunk]]], by: str, replace=(),
    limit: int | None = None, sources: dict[str, dict] | None = None,
) -> tuple[int, list[str], dict[str, int]]:
    """Save uploads; returns (pages added, names replaced, names refused).

    A file that doesn't fit into ``limit`` is refused as a whole, with the
    number of pages it needs, and the version it would replace stays.
    ``sources`` says where a file came from, to open or read it again.
    """
    added, new, replaced, refused = 0, [], [], {}
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, docs=True)
        ids = _file_ids(db, workspace_id)
        earlier = set(ids) & set(replace)
        room = _room(db, workspace_id, limit)
        for name, chunks in read:
            old = _passages(db, workspace_id, ids[name]) if name in ids else []
            known = {(c.page, c.text) for c in old}
            replacing = name in earlier and known != {(c.page, c.text) for c in chunks}
            if replacing:
                known = set()
            fresh = []
            for chunk in chunks:
                if (chunk.page, chunk.text) not in known:
                    known.add((chunk.page, chunk.text))
                    fresh.append(chunk)
            if len(fresh) > room + (len(old) if replacing else 0):
                refused[name] = len(fresh)
                continue
            # Two uploads in one batch may share a name: the second adds to the first.
            earlier.discard(name)
            if replacing:
                db.execute("DELETE FROM files WHERE id = ?", (ids.pop(name),))
                replaced.append(name)
                room += len(old)
            _add_passages(db, workspace_id, ids, fresh)
            added += len(fresh)
            room -= len(fresh)
            if fresh and name not in replaced and name not in new:
                new.append(name)
            if sources and name in sources and name in ids:
                db.execute(
                    "INSERT OR REPLACE INTO sources VALUES (?, ?)",
                    (ids[name], _store().lock(sources[name], f"source:{workspace_id}")),
                )
        if new:
            _log(db, workspace_id, by, f"added {_names(new)}")
        if replaced:
            _log(db, workspace_id, by, f"replaced {_names(replaced)}")
        _check_storage(db, workspace_id)
    return added, replaced, refused


def add_passages(
    workspace_id: str, found: list[Chunk], by: str, limit: int | None = None
) -> tuple[int, dict[str, int]]:
    """Save what the workspace doesn't have yet; returns (pages added, names refused)."""
    if not found:
        return 0, {}
    refused: dict[str, int] = {}
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, docs=True)
        known = {(c.url or c.filename, c.page, c.text) for c in _passages(db, workspace_id)}
        files: dict[str, list[Chunk]] = {}
        for chunk in found:
            key = (chunk.url or chunk.filename, chunk.page, chunk.text)
            if key not in known:
                known.add(key)
                files.setdefault(chunk.filename, []).append(chunk)
        room = _room(db, workspace_id, limit)
        ids, names, added = _file_ids(db, workspace_id), [], 0
        for name, fresh in files.items():
            if len(fresh) > room:
                refused[name] = len(fresh)
                continue
            _add_passages(db, workspace_id, ids, fresh)
            room -= len(fresh)
            added += len(fresh)
            names.append(name)
        if names:
            _log(db, workspace_id, by, f"added {_names(names)}")
        _check_storage(db, workspace_id)
    return added, refused


def file_sources(workspace_id: str) -> dict[str, dict]:
    """Where files came from, by name. Files that were uploaded are not in it."""
    store = _store()
    with _reading(workspace_id) as db:
        rows = db.execute(
            "SELECT f.name, s.data FROM sources s JOIN files f ON f.id = s.file "
            "WHERE f.workspace = ?", (workspace_id,),
        ).fetchall()
    return {store.open(r["name"], f"file:{workspace_id}"):
            store.open(r["data"], f"source:{workspace_id}") for r in rows}


def claim_drive_file(drive_id: str, account: str) -> bool:
    """Whether this person may add a private Drive file.

    The app's Google address can open every file that was shared with it, by
    anyone. So a private file belongs to the first person who adds it: knowing
    its link must not be enough to read it through the app.
    """
    with _writing() as db:
        db.execute("INSERT OR IGNORE INTO drive_files VALUES (?, ?)",
                   (_hash_code(drive_id), account))
        row = db.execute("SELECT account FROM drive_files WHERE id_hash = ?",
                         (_hash_code(drive_id),)).fetchone()
    return row["account"] == account


def remove_file(workspace_id: str, name: str, by: str) -> None:
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, docs=True)
        file_id = _file_ids(db, workspace_id).get(name)
        if file_id is not None:
            db.execute("DELETE FROM files WHERE id = ?", (file_id,))
            _log(db, workspace_id, by, f"deleted {name}")


def clear_workspace(workspace_id: str, by: str) -> None:
    """Delete every document and chat, and the file names in the history."""
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, docs=True)
        for table in ("files", "chats", "events"):
            db.execute(f"DELETE FROM {table} WHERE workspace = ?", (workspace_id,))
        db.execute("UPDATE workspaces SET embedding_model = '' WHERE id = ?", (workspace_id,))
        _log(db, workspace_id, by, "deleted all documents and chats")
    _forget_library(workspace_id)
    _empty_journal()


def passages_to_embed(workspace_id: str, model: str) -> list[tuple[int, str]]:
    """(passage id, text) without a vector from this model."""
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT embedding_model FROM workspaces WHERE id = ?", (workspace_id,)
        ).fetchone()
        if row is None:
            raise Gone
        other_model = row["embedding_model"] != model
        return [(r["id"], value["text"])
                for r, value in _read_passages(db, workspace_id, vectors=True)
                if other_model or r["vector"] is None]


def save_vectors(workspace_id: str, model: str, vectors: dict[int, list[float]]) -> None:
    store = _store()
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, docs=True)
        # Vectors from different models can't be mixed.
        db.execute(
            "UPDATE passages SET vector = NULL WHERE file IN "
            "(SELECT f.id FROM files f JOIN workspaces w ON w.id = f.workspace "
            " WHERE w.id = ? AND w.embedding_model != ?)", (workspace_id, model),
        )
        db.execute("UPDATE workspaces SET embedding_model = ? WHERE id = ?", (model, workspace_id))
        for passage, vector in vectors.items():  # one deleted meanwhile matches nothing
            db.execute(
                "UPDATE passages SET vector = ? WHERE id = ?",
                (store.lock(np.asarray(vector, dtype=np.float32).tobytes(),
                            f"passage:{workspace_id}"), passage),
            )


# ---------------------------------------------------------------------------
# Chats
# ---------------------------------------------------------------------------

@dataclass
class Chat:
    id: str
    title: str
    updated: float
    creator: str  # account key, "" for a guest


def chats(workspace_id: str) -> list[Chat]:
    """Every chat, most recent first."""
    with _reading(workspace_id) as db:
        rows = db.execute(
            "SELECT * FROM chats WHERE workspace = ? ORDER BY updated DESC, rowid DESC",
            (workspace_id,),
        ).fetchall()
    return [
        Chat(r["id"], _store().open(r["title"], f"chat:{workspace_id}"), r["updated"], r["creator"])
        for r in rows
    ]


def _chat_title(question: str) -> str:
    title = " ".join(question.split())
    return (title[:47].rstrip() + "...") if len(title) > 50 else title or "Untitled chat"


def messages(workspace_id: str, chat_id: str) -> list[dict]:
    """The messages in order, each answer right under its question."""
    with _reading(workspace_id) as db:
        rows = db.execute(
            "SELECT * FROM messages WHERE workspace = ? AND chat = ? "
            "ORDER BY COALESCE(question, id), id", (workspace_id, chat_id),
        ).fetchall()
    return [
        {**_message_from_dict(_store().open(r["data"], f"message:{workspace_id}")),
         "id": r["id"], "at": r["at"], "visitor": r["visitor"]}
        for r in rows
    ]


def add_message(
    workspace_id: str, chat_id: str, message: dict, *,
    question: int | None = None, creator: str = "", visitor: str = "", mark: str = "",
) -> int | None:
    """Save a message; returns its id. With a ``mark``, ``saved_answer`` finds it.

    An answer names the ``question`` it belongs to. It is dropped (None) when
    that was deleted while the answer was being written.
    """
    store = _store()
    with _writing(workspace_id) as db:
        new = not db.execute(
            "SELECT 1 FROM chats WHERE workspace = ? AND id = ?", (workspace_id, chat_id)
        ).fetchone()
        if question is not None:
            if not db.execute(
                "SELECT 1 FROM messages WHERE id = ? AND workspace = ? AND chat = ?",
                (question, workspace_id, chat_id),
            ).fetchone():
                if new:
                    _changed(db, workspace_id, chats=True)  # raises Gone when it applies
                return None
        if new:
            _changed(db, workspace_id, chats=True)
        db.execute(
            "INSERT INTO chats (workspace, id, title, updated, creator) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT DO UPDATE SET updated = excluded.updated, version = version + 1",
            (workspace_id, chat_id,
             store.lock(_chat_title(message["content"]), f"chat:{workspace_id}"), now(), creator),
        )
        saved = db.execute(
            "INSERT INTO messages (workspace, chat, question, at, visitor, data) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (workspace_id, chat_id, question, now(), visitor,
             store.lock(_message_to_dict(message), f"message:{workspace_id}")),
        ).lastrowid
        if mark:
            db.execute("INSERT INTO answered VALUES (?, ?, ?)", (saved, workspace_id, mark))
        return saved


def answer_mark(space: Workspace, question: str, files: list[str], model: str) -> str:
    """What must be the same for an answer to be used again.

    Any change to the documents gives the workspace a new ``docs_version``.
    """
    asked = " ".join(question.casefold().split()).rstrip(" ?.!\u0964")
    return _store().mark([space.id, space.docs_version, sorted(files), model, asked])


def saved_answer(workspace_id: str, mark: str) -> dict | None:
    """The latest answer with this mark. It is gone when its chat is."""
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT m.data, m.at FROM answered a JOIN messages m ON m.id = a.message "
            "WHERE a.workspace = ? AND a.mark = ? AND m.at > ? ORDER BY m.id DESC LIMIT 1",
            (workspace_id, mark, now() - REUSE_DAYS * DAY),
        ).fetchone()
    if row is None:
        return None
    return {**_message_from_dict(_store().open(row["data"], f"message:{workspace_id}")),
            "at": row["at"]}


def drop_failed_turn(workspace_id: str, chat_id: str, message_id: int) -> str:
    """Delete an unanswered question, or a failed answer and its question.

    Returns the question, or "" when someone else was faster.
    """
    with _writing(workspace_id) as db:
        row = db.execute(
            "SELECT COALESCE(question, id) AS question FROM messages "
            "WHERE id = ? AND workspace = ? AND chat = ?", (message_id, workspace_id, chat_id),
        ).fetchone()
        if row is None:
            return ""
        turn = db.execute(
            "SELECT id, data FROM messages WHERE COALESCE(question, id) = ? ORDER BY id",
            (row["question"],),
        ).fetchall()
        opened = [_store().open(r["data"], f"message:{workspace_id}") for r in turn]
        if any(m["role"] == "assistant" and not m.get("is_error") for m in opened):
            return ""
        db.execute("DELETE FROM messages WHERE COALESCE(question, id) = ?", (row["question"],))
        db.execute("UPDATE chats SET version = version + 1 WHERE workspace = ? AND id = ?",
                   (workspace_id, chat_id))
        return opened[0]["content"] if opened[0]["role"] == "user" else ""


def delete_chat(workspace_id: str, chat_id: str, by: str) -> None:
    with _writing(workspace_id) as db:
        _changed(db, workspace_id, chats=True)
        db.execute("DELETE FROM chats WHERE workspace = ? AND id = ?", (workspace_id, chat_id))
        _log(db, workspace_id, by, "deleted a chat")


# ---------------------------------------------------------------------------
# Without an account: in memory here, and saved in the visitor's browser
# ---------------------------------------------------------------------------

# There are no fixed limits, only what fits into this server's memory at the moment.
PAGE_MEMORY = 22_000  # bytes to search one page; measured: 17,000, less with many pages
HERE_MINUTES = 10  # how long one stays in memory after its last window closed
HERE_START = 15_000_000  # bytes that must be free for one more
_SEAL = "a workspace in its visitor's browser"


def here_problem() -> str | None:
    """Why nobody can start without an account right now, or None."""
    return _no_room_here() if sign_up_rules().trying else "You need an account."


def _no_room_here(pages: int = 0) -> str | None:
    close_forgotten()
    if free_memory() < max(HERE_START, pages * PAGE_MEMORY):
        return "Many people are trying the app right now. Try again in a few minutes."
    return None


def start_here() -> tuple[str, str]:
    """A workspace that is saved nowhere on this server; returns (id, token)."""
    problem = here_problem()
    if problem:
        raise StorageError(problem)
    store, workspace, token = _Here(), secrets.token_hex(8), generate_workspace_token()
    with _transaction(store) as db:
        db.execute(_NEW_WORKSPACE, (
            workspace, hash_token(token), store.lock(token, f"token:{workspace}"),
            store.lock("My workspace", f"name:{workspace}"), now(), now(), None, None))
    _keep_open(workspace, store)
    return workspace, token


def _keep_open(workspace_id: str, store: _Here) -> None:
    with _here_lock:
        _here[workspace_id] = store
        if len(_here) == 1:  # so that they also go when nobody opens the app again
            threading.Thread(target=_watch_idle, daemon=True).start()


def _watch_idle() -> None:
    while _here:
        time.sleep(60)
        close_forgotten()


def close_forgotten() -> None:
    late = time.monotonic() - HERE_MINUTES * 60
    idle = [w for w, store in list(_here.items()) if store.seen < late]
    for workspace_id in idle:
        _close_here(workspace_id)
    if idle:
        give_memory_back()


def give_memory_back() -> None:
    """Python keeps freed memory for itself, and nobody new could start then."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass  # not Linux


def _close_here(workspace_id: str) -> None:
    with _here_lock:
        store = _here.pop(workspace_id, None)
    _forget_library(workspace_id)
    if store:
        with store.turn:
            store.closed = True
            store.db.close()


def here_copy(workspace_id: str) -> tuple[str, str] | None:
    """(code, version) of what the browser should have, None for other workspaces."""
    store = _here.get(workspace_id)
    return (store.code, store.version) if store else None


def sealed_copy(code: str) -> tuple[bytes, str] | None:
    """The workspace for its browser, and its version. Only this server can open it."""
    for store in list(_here.values()):
        if hmac.compare_digest(store.code.encode(), code.encode()):
            with _transaction(store, write=False) as db:
                contents, version = db.serialize(), store.version
            return store.lock(zlib.compress(contents, 1), _SEAL), version
    return None


def open_copy(blob: bytes) -> tuple[str, str]:
    """Open what a browser kept; returns (id, token).

    The seal shows that this server made it, so nobody can send a database
    they made or changed themselves.
    """
    try:
        contents = zlib.decompress(_store().open_bytes(blob, _SEAL))
    except (InvalidTag, zlib.error, ValueError):
        raise StorageError("The copy in this browser can't be opened any more.") from None
    store = _Here(contents)
    with _transaction(store, write=False) as db:
        row, pages = db.execute("SELECT * FROM workspaces").fetchone(), _pages(db)
    space = _read_workspace(row)
    if space.id not in _here:  # else another window has it open, and that one is newer
        if workspace(space.id):
            raise Moved
        problem = _no_room_here(pages)  # their own documents, even when nobody new may start
        if problem:
            raise StorageError(problem)
        _keep_open(space.id, store)
    return space.id, space.token


def move_to_account(workspace_id: str, username: str, rules: SignUp | None) -> None:
    """Save a workspace from someone's browser here, as their own.

    Every row is copied as it is, so nothing has to be read or searched anew.
    """
    source = _here.get(workspace_id)
    if source is None:
        raise Gone

    def rows(sql: str) -> list[dict]:
        return [dict(r) for r in old.execute(sql).fetchall()]

    def add(table: str, row: dict) -> int:
        names = ", ".join(row)
        return new.execute(f"INSERT INTO {table} ({names}) VALUES ({', '.join('?' * len(row))})",
                           tuple(row.values())).lastrowid

    with _transaction(source, write=False) as old, _writing() as new:
        if rules and _owned(new, username) >= rules.workspaces:
            raise _one_too_many(rules)
        for row in rows("SELECT * FROM workspaces"):
            add("workspaces", {**row, "chat_days": DEFAULT_DAYS, "doc_days": DEFAULT_DAYS,
                               "last_used": now(), "version": row["version"] + 1})
        add("members", {"workspace": workspace_id, "account": user_key(username), "role": OWNER})
        if rules:
            pages = max(min(rules.pages, default_page_limit()), _pages(old))
            add("limits", {"workspace": workspace_id, "pages": pages})
        files, messages = {}, {}
        for row in rows("SELECT * FROM files ORDER BY id"):
            number = row.pop("id")  # the numbers here are taken by others
            files[number] = add("files", row)
        for row in rows("SELECT * FROM passages ORDER BY id"):  # zipped in this order
            del row["id"]
            add("passages", {**row, "file": files[row["file"]]})
        for row in rows("SELECT * FROM sources"):
            add("sources", {**row, "file": files[row["file"]]})
        for row in rows("SELECT * FROM chats ORDER BY rowid"):
            add("chats", {**row, "creator": user_key(username)})
        for row in rows("SELECT * FROM messages ORDER BY id"):  # a question before its answer
            number = row.pop("id")
            messages[number] = add("messages", {**row, "question": messages.get(row["question"])})
        for row in rows("SELECT * FROM answered"):
            add("answered", {**row, "message": messages[row["message"]]})
        for row in rows("SELECT * FROM events ORDER BY id"):
            del row["id"]
            add("events", row)
        for row in rows("SELECT * FROM protection"):
            add("protection", row)
        _log(new, workspace_id, username, "saved the workspace in their account")
        if _used_bytes(new) > capacity():
            raise Full
    _close_here(workspace_id)


# ---------------------------------------------------------------------------
# Clearing after a time
# ---------------------------------------------------------------------------

def set_timers(workspace_id: str, chat_days: float | None, doc_days: float | None, by: str) -> None:
    def words(days: float | None) -> str:
        return "never" if days is None else f"after {span(days)}"

    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute("UPDATE workspaces SET chat_days = ?, doc_days = ? WHERE id = ?",
                   (chat_days, doc_days, workspace_id))
        _log(db, workspace_id, by,
             f"set clearing: chats {words(chat_days)}, documents {words(doc_days)}")


def chats_to_clear(workspace_id: str, chat_days: float | None) -> int:
    """How many chats this setting would delete right away."""
    if chat_days is None:
        return 0
    with _reading(workspace_id) as db:
        return db.execute(
            "SELECT COUNT(*) FROM chats WHERE workspace = ? AND updated < ?",
            (workspace_id, now() - chat_days * DAY),
        ).fetchone()[0]


def touch(space: Workspace) -> None:
    """Note that the workspace is in use. Once an hour is enough."""
    if now() - space.last_used > 3600:
        with _writing(space.id) as db:
            db.execute("UPDATE workspaces SET last_used = ? WHERE id = ?", (now(), space.id))
        space.last_used = now()


def purge(every: float = 60.0) -> None:
    """Delete what has passed its time, in all workspaces.

    Runs before anyone is shown anything, so expired data is never seen again.
    """
    store = _store()
    if 0 <= now() - store.last_purge < every:
        return
    store.last_purge = now()
    for replaced in (_replaced_path(), store.path.with_name(BEFORE_ZIP)):
        if replaced.exists() and now() - replaced.stat().st_mtime > REPLACED_DAYS * DAY:
            replaced.unlink(missing_ok=True)
    cleared: list[str] = []
    with _reading() as db:  # looking is cheap and doesn't make anyone wait
        due = db.execute(
            "SELECT EXISTS (SELECT 1 FROM chats c JOIN workspaces w ON w.id = c.workspace "
            "               WHERE c.updated < ? - w.chat_days * ?) "
            "OR EXISTS (SELECT 1 FROM files f JOIN workspaces w ON w.id = f.workspace "
            "           WHERE w.last_used < ? - w.doc_days * ?) "
            "OR EXISTS (SELECT 1 FROM invites WHERE expires < ?) "
            "OR EXISTS (SELECT 1 FROM sessions WHERE expires < ?) "
            "OR EXISTS (SELECT 1 FROM events WHERE at < ?)",
            (now(), DAY, now(), DAY, now(), now(), now() - EVENT_DAYS * DAY),
        ).fetchone()[0]
    if not due:
        return
    with _writing() as db:
        db.execute("DELETE FROM invites WHERE expires < ?", (now(),))
        db.execute("DELETE FROM sessions WHERE expires < ?", (now(),))
        db.execute("DELETE FROM events WHERE at < ?", (now() - EVENT_DAYS * DAY,))
        for row in db.execute(
            "SELECT id, last_used, chat_days, doc_days FROM workspaces "
            "WHERE chat_days IS NOT NULL OR doc_days IS NOT NULL"
        ).fetchall():
            chats_gone = files_gone = 0
            if row["chat_days"] is not None:
                chats_gone = db.execute(
                    "DELETE FROM chats WHERE workspace = ? AND updated < ?",
                    (row["id"], now() - row["chat_days"] * DAY),
                ).rowcount
            if row["doc_days"] is not None and row["last_used"] < now() - row["doc_days"] * DAY:
                files_gone = db.execute(
                    "DELETE FROM files WHERE workspace = ?", (row["id"],)
                ).rowcount
                if files_gone:  # the history names the files
                    db.execute("DELETE FROM events WHERE workspace = ?", (row["id"],))
            if chats_gone or files_gone:
                _changed(db, row["id"], docs=bool(files_gone))
                parts = [_count(chats_gone, "chat")] * bool(chats_gone) \
                    + [_count(files_gone, "file")] * bool(files_gone)
                _log(db, row["id"], "", f"Cleared automatically: {' and '.join(parts)}")
                cleared.append(row["id"])
    for workspace_id in cleared:
        _forget_library(workspace_id)
    if cleared:
        _empty_journal()


def _empty_journal() -> None:
    """Deleted text must not live on in SQLite's journal file."""
    with _connection(_store()) as db:
        db.execute("PRAGMA wal_checkpoint(TRUNCATE)")


# ---------------------------------------------------------------------------
# How full the server is
# ---------------------------------------------------------------------------

def _disk_bytes() -> float:
    """The size of the disk the database is on."""
    try:
        return float(os.environ["STORAGE_LIMIT_MB"]) * 1e6
    except (KeyError, ValueError):
        return float(shutil.disk_usage(_store().path.parent).total)


def capacity() -> float:
    """What the database may grow to: a third of the disk.

    A restore needs the rest, for the uploaded backup and for the copy of what
    it replaces.
    """
    return _disk_bytes() / 3


def _used_bytes(db) -> int:
    pages, free, size = (
        db.execute(f"PRAGMA {name}").fetchone()[0]
        for name in ("page_count", "freelist_count", "page_size")
    )
    return (pages - free) * size  # deleted space is used again


def memory() -> tuple[float, float] | None:
    """(used, allowed) bytes of memory in a container, None elsewhere."""
    try:
        allowed = float((CGROUP / "memory.max").read_text())
        stat = dict(line.split() for line in (CGROUP / "memory.stat").read_text().splitlines())
        return float(stat["anon"]), allowed
    except (OSError, ValueError, KeyError):  # "max" means there is no limit
        return None


def free_memory() -> float:
    """Bytes that can still be used here without risk."""
    use = memory()
    return use[1] * 0.92 - use[0] if use else float("inf")


CGROUP = Path("/sys/fs/cgroup")
WARN_AT = 0.7


@dataclass
class Usage:
    used: float
    capacity: float
    memory: tuple[float, float] | None

    @property
    def share(self) -> float:
        return min(1.0, self.used / self.capacity) if self.capacity else 1.0

    @property
    def memory_share(self) -> float:
        return min(1.0, self.memory[0] / self.memory[1]) if self.memory else 0.0

    @property
    def warning(self) -> str:
        """For admins, "" while there is plenty of room."""
        if self.share >= WARN_AT:
            return (f"Storage is {self.share:.0%} full. Delete documents that are no longer "
                    "needed, shorten the clearing times, or move to a larger plan.")
        if self.memory_share >= WARN_AT:
            return (f"Memory is {self.memory_share:.0%} full. If the app gets slow or restarts, "
                    "move to a larger plan or split large workspaces.")
        return ""


def usage() -> Usage:
    with _reading() as db:
        used = _used_bytes(db)
    return Usage(used, capacity(), memory())


def read_setting(name: str):
    """A setting of the whole app, or None. Kept encrypted: it may be a key."""
    with _reading() as db:
        row = db.execute("SELECT value FROM meta WHERE name = ?", (f"setting {name}",)).fetchone()
    return _store().open(row["value"], f"setting:{name}") if row else None


def save_setting(name: str, value) -> None:
    with _writing() as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)",
                   (f"setting {name}", _store().lock(value, f"setting:{name}")))


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(now()))


def questions_today(who: str) -> int:
    with _reading() as db:
        row = db.execute("SELECT count FROM questions WHERE day = ? AND who = ?",
                         (_today(), who)).fetchone()
    return row["count"] if row else 0


def count_question(who: str, limit: int) -> bool:
    """Count one more question for today; False when the limit was reached."""
    with _writing() as db:
        db.execute("DELETE FROM questions WHERE day < ?", (_today(),))
        db.execute("INSERT OR IGNORE INTO questions VALUES (?, ?, 0)", (_today(), who))
        return db.execute(
            "UPDATE questions SET count = count + 1 WHERE day = ? AND who = ? AND count < ?",
            (_today(), who, limit),
        ).rowcount == 1


def questions_by_person() -> list[tuple[str, int]]:
    """Today's questions with a team key, the most first."""
    with _reading() as db:
        return [(r["who"], r["count"]) for r in db.execute(
            "SELECT who, count FROM questions WHERE day = ? AND count > 0 "
            "ORDER BY count DESC, who", (_today(),))]


REUSED = "saved answers"  # counted like a model, without a provider


def count_spent(provider: str, model: str, tokens: int) -> None:
    """Count one more request to a model with a team key."""
    with _writing() as db:
        db.execute("DELETE FROM spent WHERE day < ?", (_today(),))
        db.execute(
            "INSERT INTO spent VALUES (?, ?, ?, 1, ?) ON CONFLICT DO UPDATE SET "
            "requests = requests + 1, tokens = tokens + excluded.tokens",
            (_today(), provider, model, tokens),
        )


def spent_today() -> dict[tuple[str, str], tuple[int, int]]:
    """{(provider, model): (requests, tokens)}"""
    with _reading() as db:
        return {(r["provider"], r["model"]): (r["requests"], r["tokens"]) for r in db.execute(
            "SELECT * FROM spent WHERE day = ?", (_today(),))}


def day_started() -> float:
    """When today's counting began: midnight in UTC."""
    return now() // DAY * DAY


def default_page_limit() -> int:
    with _reading() as db:
        row = db.execute("SELECT value FROM meta WHERE name = 'page limit'").fetchone()
    return int(row["value"]) if row else PAGE_LIMIT


def set_default_page_limit(pages: int) -> None:
    with _writing() as db:
        db.execute("INSERT OR REPLACE INTO meta VALUES ('page limit', ?)", (int(pages),))


def page_limit(workspace_id: str) -> int:
    with _reading(workspace_id) as db:
        row = db.execute(
            "SELECT pages FROM limits WHERE workspace = ?", (workspace_id,)
        ).fetchone()
    return row["pages"] if row else default_page_limit()


def set_page_limit(workspace_id: str, pages: int | None) -> None:
    """A limit of its own for one workspace; None goes back to the usual one."""
    with _writing(workspace_id) as db:
        _changed(db, workspace_id)
        db.execute("DELETE FROM limits WHERE workspace = ?", (workspace_id,))
        if pages is not None:
            db.execute("INSERT INTO limits VALUES (?, ?)", (workspace_id, int(pages)))


@dataclass
class Size:
    workspace: str
    owner: str  # account key, "" without one
    pages: int
    limit: int


def largest_workspaces(count: int = 10) -> list[Size]:
    usual = default_page_limit()
    with _reading() as db:
        rows = db.execute(
            "SELECT w.id, COUNT(p.id) AS pages, l.pages AS own_limit, "
            "(SELECT MIN(account) FROM members WHERE workspace = w.id AND role = 'owner') AS owner "
            "FROM workspaces w LEFT JOIN files f ON f.workspace = w.id "
            "LEFT JOIN passages p ON p.file = f.id LEFT JOIN limits l ON l.workspace = w.id "
            "GROUP BY w.id ORDER BY pages DESC, w.id LIMIT ?", (count,),
        ).fetchall()
    return [Size(r["id"], r["owner"] or "", r["pages"], r["own_limit"] or usual) for r in rows]


# ---------------------------------------------------------------------------
# Backup, restore, and files from before the database
# ---------------------------------------------------------------------------

def _replaced_path() -> Path:
    return _store().path.with_name("before-restore.db")


def _copy_to(path: Path, store: _Store | None = None) -> None:
    """A complete copy of the database as it is now, while others keep working."""
    path.unlink(missing_ok=True)
    os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
    copy = sqlite3.connect(path)
    try:
        with _connection(store or _store()) as db:
            db.backup(copy)
        copy.execute("PRAGMA journal_mode=DELETE")  # one file, nothing beside it
    finally:
        copy.close()


def backup() -> bytes:
    """Everything in one file, still encrypted: it is no use without DATA_KEY."""
    path = _store().path.with_name(f"backup-{secrets.token_hex(4)}.tmp")
    try:
        _copy_to(path)
        return path.read_bytes()
    finally:
        path.unlink(missing_ok=True)


def restore(data: bytes) -> int:
    """Replace everything with a backup; returns its number of workspaces.

    What was there before is kept as before-restore.db for a week.
    """
    store = _store()
    path = store.path.with_name(f"restore-{secrets.token_hex(4)}.tmp")
    try:
        os.close(os.open(path, os.O_RDWR | os.O_CREAT, 0o600))
        path.write_bytes(data)
        copy = sqlite3.connect(path)
        copy.row_factory = sqlite3.Row
        try:
            count = _check_backup(store, copy)
            _copy_to(_replaced_path())
            with _connection(store) as db:
                copy.backup(db)
                db.execute("PRAGMA journal_mode=WAL")
                db.executescript(_SCHEMA)  # a backup from an older version
        finally:
            copy.close()
    finally:
        for left in (path, path.with_name(path.name + "-wal"), path.with_name(path.name + "-shm")):
            left.unlink(missing_ok=True)
    with _writing() as db:
        # Restoring is using: the documents must not clear the moment they are
        # back. The higher versions make every open window redraw.
        db.execute(
            "UPDATE workspaces SET last_used = ?, version = version + 1000, "
            "docs_version = docs_version + 1000, chats_version = chats_version + 1000", (now(),),
        )
    with _libraries_lock:
        _libraries.clear()
    _zip_old_passages(store)  # a backup from an older version
    return count


def _check_backup(store: _Store, copy: sqlite3.Connection) -> int:
    try:
        if copy.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise StorageError("This backup is damaged.")
        check = copy.execute("SELECT value FROM meta WHERE name = 'key check'").fetchone()
        store.open(check["value"], "meta")
        return copy.execute("SELECT COUNT(*) FROM workspaces").fetchone()[0]
    except InvalidTag:
        raise StorageError("This backup was made with another DATA_KEY, "
                           "so this app can't read it.") from None
    except (sqlite3.Error, TypeError):
        raise StorageError("This file is not a DocuAsk backup.") from None


def old_copies() -> list[Path]:
    """The unencrypted files that were imported."""
    return sorted((_store().path.parent / "old").glob("rag_store_*"))


def delete_old_copies() -> int:
    files = old_copies()
    for path in files:
        path.unlink(missing_ok=True)
    folder = _store().path.parent / "old"
    if folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
    return len(files)


# ---------------------------------------------------------------------------
# What one screen works with
# ---------------------------------------------------------------------------

@dataclass
class AppState:
    chunks: list[Chunk] = field(default_factory=list)
    index: BM25Index | None = None
    embeddings: np.ndarray | None = None
    embedding_model: str = ""
    messages: list[dict] = field(default_factory=list)  # of the open chat
    chat_id: str = ""
    chats: list[Chat] = field(default_factory=list)
    sources: dict[str, dict] = field(default_factory=dict)


def load_state(space: Workspace, chat_id: str) -> AppState:
    docs = library(space)
    return AppState(
        chunks=docs.chunks, index=docs.index, embeddings=docs.embeddings,
        embedding_model=space.embedding_model, messages=messages(space.id, chat_id),
        chat_id=chat_id, chats=chats(space.id), sources=file_sources(space.id),
    )


def only_files(state: AppState, names: list[str]) -> AppState:
    """The documents of the named files, ready to search. Chats are left out."""
    keep = [i for i, c in enumerate(state.chunks) if c.filename in names]
    chunks = [state.chunks[i] for i in keep]
    return AppState(
        chunks=chunks, index=BM25Index.build(chunks) if chunks else None,
        embeddings=state.embeddings[keep] if state.embeddings is not None and keep else None,
        embedding_model=state.embedding_model,
    )


def _chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "text": chunk.text, "filename": chunk.filename, "page": chunk.page,
        "chunk_id": chunk.chunk_id, "url": chunk.url, "section": chunk.section,
    }


def _chunk_from_dict(data: dict) -> Chunk:
    return Chunk(
        text=data.get("text", ""), filename=data.get("filename", ""),
        page=int(data.get("page", 1)), chunk_id=int(data.get("chunk_id", 0)),
        url=data.get("url", ""), section=data.get("section", ""),
    )


_FLAGS = ("line", "sources_expanded", "is_error", "note", "by", "sent", "reused")  # kept only when set


def _message_to_dict(message: dict) -> dict:
    data = {
        "role": message.get("role", "assistant"),
        "content": message.get("content", ""),
        "ts": message.get("ts", ""),
        **{flag: message[flag] for flag in _FLAGS if message.get(flag)},
    }
    if message.get("sources"):
        data["sources"] = [
            {"chunk": _chunk_to_dict(chunk), "score": float(score)}
            for chunk, score in message["sources"]
        ]
    return data


def _message_from_dict(data: dict) -> dict:
    message = {
        "role": data.get("role", "assistant"),
        "content": data.get("content", ""),
        "ts": data.get("ts", ""),
        **{flag: data[flag] for flag in _FLAGS if data.get(flag)},
    }
    if data.get("sources"):
        message["sources"] = [
            (_chunk_from_dict(item["chunk"]), float(item.get("score", 0.0)))
            for item in data["sources"] if item.get("chunk")
        ]
    return message


# ---------------------------------------------------------------------------
# JSON files from earlier versions
# ---------------------------------------------------------------------------

def _import_old_files(store: _Store) -> None:
    for path in sorted(store.path.parent.glob("rag_store_*.json")):
        try:
            _import_old_file(store, path)
        except Exception as exc:
            # Left where it is: nothing is lost, and the next start tries again.
            get_logger().error(
                "import failed file=%s reason=%s", path.name, type(exc).__name__
            )
            continue
        kept = path.parent / "old"
        kept.mkdir(mode=0o700, exist_ok=True)
        path.replace(kept / path.name)
        (kept / path.name).chmod(0o600)
        vectors = path.with_suffix(".embeddings.npy")
        if vectors.exists():
            vectors.replace(kept / vectors.name)
        path.with_name(path.name + ".lock").unlink(missing_ok=True)


def _import_old_file(store: _Store, path: Path) -> None:
    workspace_id = path.stem.removeprefix("rag_store_")  # it is the token's hash
    saved_at = path.stat().st_mtime
    old = json.loads(path.read_text(encoding="utf-8"))
    chunks = [_chunk_from_dict(c) for c in old.get("chunks", [])]
    talks = [c for c in [
        *old.get("chats", []),
        {"id": old.get("chat_id") or "main", "updated": old.get("chat_updated", ""),
         "messages": old.get("messages", [])},
    ] if c.get("messages")]

    vectors = None
    if path.with_suffix(".embeddings.npy").exists() and chunks:
        vectors = np.load(path.with_suffix(".embeddings.npy")).astype(np.float32)
        if len(vectors) != old.get("embedded_chunks", len(chunks)):
            vectors = None

    with _transaction(store) as db:
        if db.execute("SELECT 1 FROM workspaces WHERE id = ?", (workspace_id,)).fetchone():
            return
        db.execute(
            "INSERT INTO workspaces (id, token_hash, name, created, last_used, embedding_model, "
            "theme) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (workspace_id, workspace_id, store.lock("My workspace", f"name:{workspace_id}"),
             saved_at, saved_at, old.get("embedding_model", "") if vectors is not None else "",
             old.get("theme", "Dark")),
        )
        ids: dict[str, int] = {}
        zips: dict[str, FileZip] = {}
        for i, chunk in enumerate(chunks):
            if chunk.filename not in ids:
                zips[chunk.filename] = FileZip()
                ids[chunk.filename] = db.execute(
                    "INSERT INTO files (workspace, name, added) VALUES (?, ?, ?)",
                    (workspace_id, store.lock(chunk.filename, f"file:{workspace_id}"), saved_at),
                ).lastrowid
            vector = vectors[i].tobytes() if vectors is not None and i < len(vectors) else None
            db.execute(
                "INSERT INTO passages (file, data, vector) VALUES (?, ?, ?)",
                (ids[chunk.filename], store.lock(
                    zips[chunk.filename].pack(_chunk_to_dict(chunk)), f"passage:{workspace_id}"),
                 store.lock(vector, f"passage:{workspace_id}") if vector else None),
            )
        for talk in talks:
            first = next((m["content"] for m in talk["messages"] if m.get("role") == "user"), "")
            try:
                updated = datetime.fromisoformat(talk.get("updated") or "").timestamp()
            except ValueError:
                updated = saved_at
            db.execute(
                "INSERT INTO chats (workspace, id, title, updated) VALUES (?, ?, ?, ?)",
                (workspace_id, str(talk["id"]),
                 store.lock(_chat_title(first), f"chat:{workspace_id}"), updated),
            )
            for message in talk["messages"]:
                clean = _message_to_dict(_message_from_dict(message))
                db.execute(
                    "INSERT INTO messages (workspace, chat, at, data) VALUES (?, ?, ?, ?)",
                    (workspace_id, str(talk["id"]), updated,
                     store.lock(clean, f"message:{workspace_id}")),
                )
        _check_import(store, db, workspace_id, chunks, talks)
    get_logger().info("imported and checked workspace=%s passages=%d chats=%d",
                      workspace_id[:6], len(chunks), len(talks))


def _check_import(store: _Store, db, workspace_id: str, chunks: list[Chunk], talks: list) -> None:
    """Read everything back before the old file is put away."""
    files: dict[int, FileZip] = {}
    saved = [
        _chunk_from_dict(files.setdefault(r["file"], FileZip()).unpack(
            store.open_bytes(r["data"], f"passage:{workspace_id}")))
        for r in db.execute(
            "SELECT p.file, p.data FROM passages p JOIN files f ON f.id = p.file "
            "WHERE f.workspace = ? ORDER BY p.id", (workspace_id,))
    ]
    said = [
        store.open(r["data"], f"message:{workspace_id}")["content"]
        for r in db.execute(
            "SELECT data FROM messages WHERE workspace = ? ORDER BY id", (workspace_id,))
    ]
    if saved != chunks or said != [m.get("content", "") for t in talks for m in t["messages"]]:
        raise ValueError("the imported copy differs")
