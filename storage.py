"""Local JSON persistence for chunks, chat history and theme."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

from retrieval import BM25Index, Chunk
from telemetry import Metrics


STORE_PATH = Path("./rag_store.json")
# Token workspaces: one store file per workspace token, under rag_stores/.
# The file is named by a hash of the token, never by the token itself.
TOKENS_DIR = Path("./rag_stores")
WORKSPACE_TOKEN_CHARS = 20  # hex chars (80 bits of entropy)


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


def token_store_path(token: str) -> Path:
    digest = hashlib.sha256(normalize_workspace_token(token).encode()).hexdigest()[:32]
    return TOKENS_DIR / f"rag_store_{digest}.json"

FIRST_CHAT_ID = "main"


@dataclass
class AppState:
    chunks: list[Chunk] = field(default_factory=list)
    index: BM25Index | None = None
    # The open chat. The others wait in ``chats`` as {id, updated, messages}.
    messages: list[dict] = field(default_factory=list)
    chat_id: str = FIRST_CHAT_ID
    chat_updated: str = ""
    chats: list[dict] = field(default_factory=list)
    metrics: Metrics = field(default_factory=Metrics)
    embeddings: np.ndarray | None = None
    embedded_chunks: int = 0
    embedding_model: str = ""

def start_chat(state: AppState, chat_id: str = "") -> None:
    """Put the open chat aside and begin an empty one."""
    if state.messages:
        state.chats.append(
            {"id": state.chat_id, "updated": state.chat_updated, "messages": state.messages}
        )
    state.chat_id = chat_id or secrets.token_hex(4)
    state.chat_updated = ""
    state.messages = []


def open_chat(state: AppState, chat_id: str) -> bool:
    """Make a saved chat the open one; False if it no longer exists."""
    if chat_id == state.chat_id:
        return True
    chat = next((c for c in state.chats if c["id"] == chat_id), None)
    if chat is None:
        return False
    state.chats.remove(chat)
    start_chat(state, chat_id)
    state.messages, state.chat_updated = chat["messages"], chat["updated"]
    return True


def delete_chat(state: AppState, chat_id: str) -> None:
    if chat_id == state.chat_id:
        state.messages = []
        start_chat(state)
    else:
        state.chats = [c for c in state.chats if c["id"] != chat_id]


def list_chats(state: AppState) -> list[tuple[str, str]]:
    """(id, title) of every chat with messages, most recent first."""
    chats = list(state.chats)
    if state.messages:
        chats.append(
            {"id": state.chat_id, "updated": state.chat_updated, "messages": state.messages}
        )
    chats.sort(key=lambda c: c["updated"], reverse=True)
    return [(c["id"], _chat_title(c["messages"])) for c in chats]


def _chat_title(messages: list[dict]) -> str:
    first = next((m["content"] for m in messages if m.get("role") == "user"), "")
    title = " ".join(first.split())
    return (title[:47].rstrip() + "...") if len(title) > 50 else title or "Untitled chat"


def _select_chunks(state: AppState, keep: list[int]) -> AppState:
    chunks = [state.chunks[i] for i in keep]
    picked = AppState(
        chunks=chunks,
        index=BM25Index.build(chunks) if chunks else None,
        embedding_model=state.embedding_model,
    )
    if state.embeddings is not None:
        # Vectors cover the first ``embedded_chunks`` chunks, in order.
        rows = [i for i in keep if i < state.embedded_chunks]
        picked.embeddings = state.embeddings[rows] if rows else None
        picked.embedded_chunks = len(rows)
    return picked


def only_files(state: AppState, names: list[str]) -> AppState:
    """The documents of the named files, ready to search. Chats are left out."""
    return _select_chunks(
        state, [i for i, c in enumerate(state.chunks) if c.filename in names]
    )


def remove_file(state: AppState, name: str) -> None:
    kept = _select_chunks(
        state, [i for i, c in enumerate(state.chunks) if c.filename != name]
    )
    state.chunks, state.index = kept.chunks, kept.index
    state.embeddings, state.embedded_chunks = kept.embeddings, kept.embedded_chunks


def _chunk_to_dict(chunk: Chunk) -> dict:
    return {
        "text": chunk.text,
        "filename": chunk.filename,
        "page": chunk.page,
        "chunk_id": chunk.chunk_id,
        "url": chunk.url,
        "section": chunk.section,
    }

def _chunk_from_dict(data: dict) -> Chunk:
    return Chunk(
        text=data.get("text", ""),
        filename=data.get("filename", ""),
        page=int(data.get("page", 1)),
        chunk_id=int(data.get("chunk_id", 0)),
        url=data.get("url", ""),
        section=data.get("section", ""),
    )

def _message_to_dict(message: dict) -> dict:
    data = {
        "role": message.get("role", "assistant"),
        "content": message.get("content", ""),
        "ts": message.get("ts", ""),
    }
    if message.get("sources"):
        data["sources"] = [
            {"chunk": _chunk_to_dict(chunk), "score": float(score)}
            for chunk, score in message["sources"]
        ]
    if message.get("sources_expanded"):
        data["sources_expanded"] = True
    if message.get("is_error"):
        data["is_error"] = True
    if message.get("note"):
        data["note"] = message["note"]
    return data

def _message_from_dict(data: dict) -> dict:
    message = {
        "role": data.get("role", "assistant"),
        "content": data.get("content", ""),
        "ts": data.get("ts", ""),
    }
    sources = data.get("sources") or []
    if sources:
        message["sources"] = [
            (_chunk_from_dict(item["chunk"]), float(item.get("score", 0.0)))
            for item in sources
            if item.get("chunk")
        ]
    if data.get("sources_expanded"):
        message["sources_expanded"] = True
    if data.get("is_error"):
        message["is_error"] = True
    if data.get("note"):
        message["note"] = data["note"]
    return message

_thread_locks: dict[str, threading.Lock] = {}


@contextmanager
def store_lock(path: Path = STORE_PATH):
    """Let one session at a time read, change and save a workspace.

    Hold it only for quick work: everyone else in the workspace waits.
    The lock file also covers a second copy of the app on the same folder.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    thread_lock = _thread_locks.setdefault(str(path.resolve()), threading.Lock())
    with thread_lock, open(path.with_name(path.name + ".lock"), "w") as lock_file:
        if fcntl:
            fcntl.flock(lock_file, fcntl.LOCK_EX)  # released when the file closes
        yield


def store_mtime(path: Path = STORE_PATH) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def store_changed(path: Path = STORE_PATH, known_mtime: float | None = None) -> bool:
    """True if the store file exists and changed since ``known_mtime``."""
    current = store_mtime(path)
    return current is not None and current != known_mtime


def load_state_if_changed(
    path: Path = STORE_PATH, known_mtime: float | None = None
) -> tuple[AppState, str, float] | None:
    """Load the store only if it changed since ``known_mtime``.

    Lets every browser session on one server adopt documents another
    visitor indexed, instead of keeping its own stale copy. Returns
    (state, theme, current_mtime) or None when nothing changed.
    """
    current = store_mtime(path)
    if current is None or current == known_mtime:
        return None
    loaded = load_state(path)
    if loaded is None:
        return None
    state, theme = loaded
    return state, theme, current


def save_state(state: AppState, theme: str = "Dark", path: Path = STORE_PATH) -> None:
    """Atomically persist chunks + chat history (never credentials)."""
    payload = {
        "version": 1,
        "theme": theme,
        "embedding_model": state.embedding_model,
        "embedded_chunks": state.embedded_chunks,
        "chunks": [_chunk_to_dict(c) for c in state.chunks],
        "messages": [_message_to_dict(m) for m in state.messages],
        "chat_id": state.chat_id,
        "chat_updated": state.chat_updated,
        "chats": [
            {**chat, "messages": [_message_to_dict(m) for m in chat["messages"]]}
            for chat in state.chats
        ],
    }
    if state.embeddings is not None and len(state.embeddings):
        # Vectors are large: keep them in a sidecar NumPy file.
        np.save(path.with_suffix(".embeddings.npy"), state.embeddings)
    else:
        # Deleted documents must not leave their vectors behind.
        path.with_suffix(".embeddings.npy").unlink(missing_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.chmod(0o600)
    tmp.replace(path)

def load_state(path: Path = STORE_PATH) -> tuple[AppState, str] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        chunks = [_chunk_from_dict(c) for c in payload.get("chunks", [])]
        messages = [_message_from_dict(m) for m in payload.get("messages", [])]
        state = AppState(
            chunks=chunks,
            messages=messages,
            # Stores saved before chats existed hold one conversation.
            chat_id=payload.get("chat_id") or FIRST_CHAT_ID,
            chat_updated=payload.get("chat_updated", ""),
            chats=[
                {
                    "id": str(chat["id"]),
                    "updated": chat.get("updated", ""),
                    "messages": [_message_from_dict(m) for m in chat.get("messages", [])],
                }
                for chat in payload.get("chats", [])
            ],
            embedding_model=payload.get("embedding_model", ""),
        )
        if chunks:
            state.index = BM25Index.build(chunks)
        emb_path = path.with_suffix(".embeddings.npy")
        if emb_path.exists() and chunks:
            try:
                embeddings = np.load(emb_path)
                # Files added after embedding have no vectors yet.
                if len(embeddings) == payload.get("embedded_chunks", len(chunks)):
                    state.embeddings = embeddings
                    state.embedded_chunks = len(embeddings)
            except Exception:
                pass
        return state, payload.get("theme", "Dark")
    except Exception:
        return None
