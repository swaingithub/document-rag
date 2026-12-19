from retrieval import BM25Index, Chunk
from storage import AppState, load_state, save_state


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


def test_corrupt_store_is_ignored(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json")
    assert load_state(path=path) is None


def test_missing_store(tmp_path):
    assert load_state(path=tmp_path / "nope.json") is None
