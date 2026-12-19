import sys
import types
from types import SimpleNamespace

from llm import embed_texts


def test_embed_texts_uses_openai_compatible_endpoint(monkeypatch):
    calls = {}

    class FakeEmbeddings:
        def create(self, model, input):
            calls["model"] = model
            calls.setdefault("batches", []).append(input)
            return SimpleNamespace(
                data=[
                    SimpleNamespace(embedding=[float(i), 1.0])
                    for i, _ in enumerate(input)
                ]
            )

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            calls["base_url"] = base_url
            calls["api_key"] = api_key
            self.embeddings = FakeEmbeddings()

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)

    vectors = embed_texts(
        "key",
        "embed-model",
        ["a", "b"],
        base_url="http://example.test/v1",
        batch_size=1,
    )

    assert len(vectors) == 2
    assert calls["model"] == "embed-model"
    assert calls["base_url"] == "http://example.test/v1"
    assert len(calls["batches"]) == 2
