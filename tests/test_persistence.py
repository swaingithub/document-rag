import os

import pytest

from retrieval import BM25Index, Chunk
from storage import (
    AppState,
    generate_workspace_token,
    load_state,
    load_state_if_changed,
    normalize_workspace_token,
    save_state,
    store_changed,
    store_mtime,
    token_store_path,
)


def test_roundtrip(tmp_path):
    path = tmp_path / "store.json"
    chunk = Chunk(
        "text", "doc.pdf", 2, 1, url="http://example.com", section="Intro"
    )
    state = AppState(chunks=[chunk], index=BM25Index.build([chunk]))
    state.messages = [
        {
            "role": "assistant",
            "content": "answer",
            "ts": "10:00",
            "sources": [(chunk, 0.5)],
            "sources_expanded": True,
        }
    ]

    save_state(state, theme="Light", path=path)
    loaded = load_state(path=path)

    assert loaded is not None
    loaded_state, theme = loaded
    assert theme == "Light"
    assert loaded_state.chunks == state.chunks
    assert loaded_state.messages[0]["content"] == "answer"
    assert loaded_state.messages[0]["sources"][0][1] == 0.5
    assert loaded_state.messages[0]["sources_expanded"] is True
    assert loaded_state.index is not None


def test_embeddings_roundtrip(tmp_path):
    import numpy as np

    path = tmp_path / "store.json"
    chunks = [
        Chunk("first text", "doc.pdf", 1, 0),
        Chunk("second text", "doc.pdf", 2, 0),
    ]
    state = AppState(chunks=chunks, embedding_model="test-embed")
    state.embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    state.embedded_chunks = 2

    save_state(state, path=path)
    loaded = load_state(path=path)

    assert loaded is not None
    loaded_state, _theme = loaded
    assert loaded_state.embedding_model == "test-embed"
    assert loaded_state.embeddings is not None
    assert np.allclose(loaded_state.embeddings, state.embeddings)
    assert loaded_state.embedded_chunks == 2


def test_corrupt_store_is_ignored(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    assert load_state(path=path) is None


def test_missing_store(tmp_path):
    assert load_state(path=tmp_path / "nope.json") is None


def test_load_state_if_changed_picks_up_other_visitors_save(tmp_path):
    path = tmp_path / "store.json"
    first = Chunk("first visitor doc", "a.txt", 1, 0)
    save_state(AppState(chunks=[first]), path=path)
    known = store_mtime(path)
    assert known is not None
    # Unchanged since known_mtime -> nothing to adopt.
    assert load_state_if_changed(path, known) is None

    # Another visitor on the same server saves new documents.
    second = Chunk("second visitor doc", "b.txt", 1, 0)
    save_state(AppState(chunks=[first, second]), path=path)
    future = known + 5
    os.utime(path, (future, future))

    changed = load_state_if_changed(path, known)
    assert changed is not None
    loaded_state, _theme, current_mtime = changed
    assert current_mtime == future
    assert [c.filename for c in loaded_state.chunks] == ["a.txt", "b.txt"]


def test_load_state_if_changed_without_store(tmp_path):
    assert load_state_if_changed(path=tmp_path / "nope.json", known_mtime=None) is None
    assert store_mtime(tmp_path / "nope.json") is None


def test_store_changed(tmp_path):
    path = tmp_path / "store.json"
    assert not store_changed(path, known_mtime=None)  # missing file
    save_state(AppState(chunks=[Chunk("one", "a.txt", 1, 0)]), path=path)
    known = store_mtime(path)
    assert not store_changed(path, known_mtime=known)
    future = known + 5
    os.utime(path, (future, future))
    assert store_changed(path, known_mtime=known)


def test_workspace_token_generation_and_normalization():
    token = generate_workspace_token()
    assert len(token) == 20
    assert all(char in "0123456789abcdef" for char in token)
    assert generate_workspace_token() != token
    grouped = "-".join(token[i : i + 5] for i in range(0, 20, 5)).upper()
    assert normalize_workspace_token(grouped) == token
    assert normalize_workspace_token(f"  {token}  ") == token
    with pytest.raises(ValueError, match="Invalid workspace token"):
        normalize_workspace_token("too-short")
    with pytest.raises(ValueError, match="Invalid workspace token"):
        normalize_workspace_token("z" * 20)


def test_token_store_path_same_token_same_file():
    token = generate_workspace_token()
    other = generate_workspace_token()
    # Same token (even typed with dashes/case) -> same workspace file.
    grouped = "-".join(token[i : i + 5] for i in range(0, 20, 5)).upper()
    assert token_store_path(grouped) == token_store_path(token)
    assert token_store_path(other) != token_store_path(token)
    # The raw token never appears in the filename (no path traversal).
    assert token not in token_store_path(token).name
    with pytest.raises(ValueError, match="Invalid workspace token"):
        token_store_path("../../etc/passwd")
