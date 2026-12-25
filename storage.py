"""Local JSON persistence for chunks, chat history and theme."""

from __future__ import annotations

import hashlib
import json
import re
import secrets
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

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

@dataclass
class AppState:
    chunks: list[Chunk] = field(default_factory=list)
    index: BM25Index | None = None
    messages: list[dict] = field(default_factory=list)
    metrics: Metrics = field(default_factory=Metrics)
    embeddings: np.ndarray | None = None
    embedded_chunks: int = 0
    embedding_model: str = ""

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
    return message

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
        "chunks": [_chunk_to_dict(c) for c in state.chunks],
        "messages": [_message_to_dict(m) for m in state.messages],
    }
    if state.embeddings is not None and len(state.embeddings):
        # Vectors are large: keep them in a sidecar NumPy file.
        np.save(path.with_suffix(".embeddings.npy"), state.embeddings)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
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
            embedding_model=payload.get("embedding_model", ""),
        )
        if chunks:
            state.index = BM25Index.build(chunks)
        emb_path = path.with_suffix(".embeddings.npy")
        if emb_path.exists() and chunks:
            try:
                embeddings = np.load(emb_path)
                if len(embeddings) == len(chunks):
                    state.embeddings = embeddings
                    state.embedded_chunks = len(embeddings)
            except Exception:
                pass
        return state, payload.get("theme", "Dark")
    except Exception:
        return None
