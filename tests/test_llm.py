import sys
import types
from types import SimpleNamespace

from llm import build_messages, embed_texts, privacy_extra_body, redact_secrets, stream_answer
from retrieval import Chunk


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


def test_redact_secrets():
    text = (
        "key sk-or-v1-abcdef123456 ghp_abcdef123456 AKIAIOSFODNN7EXAMPLE "
        "Bearer abcdefghij.klm password=hunter22 api_key: 'xyz-secret-9' "
        "-----BEGIN RSA PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"
    )
    redacted = redact_secrets(text)
    for raw in ("sk-or-v1-abcdef123456", "ghp_abcdef123456", "AKIAIOSFODNN7EXAMPLE",
                "abcdefghij.klm", "hunter22", "xyz-secret-9", "PRIVATE KEY"):
        assert raw not in redacted
    assert "[REDACTED_API_KEY]" in redacted
    assert "[REDACTED_PRIVATE_KEY]" in redacted
    # Ordinary prose is untouched.
    plain = "Passwords must be rotated every 90 days. The Adam optimizer updates learning rates."
    assert redact_secrets(plain) == plain


def test_privacy_extra_body_openrouter_only():
    deny = {"provider": {"data_collection": "deny"}}
    assert privacy_extra_body("https://openrouter.ai/api/v1") == deny
    assert privacy_extra_body("https://openrouter.ai/api/v1", deny_training=False) == {}
    assert privacy_extra_body("https://api.openai.com/v1") == {}
    assert privacy_extra_body("http://localhost:11434/v1") == {}
    assert privacy_extra_body("") == {}


def test_build_messages_redacts_secrets_in_context():
    chunk = Chunk("The key is sk-or-v1-abcdef123456 and leave is 25 days", "doc.txt", 3, 0)
    messages = build_messages("What is the key sk-or-v1-abcdef123456?", [(chunk, 1.0)], [chunk])
    sent = messages[1]["content"]
    assert "sk-or-v1-abcdef123456" not in sent
    assert "[REDACTED_API_KEY]" in sent
    assert "25 days" in sent


def test_embed_texts_openrouter_denies_training_and_redacts(monkeypatch):
    calls = {}

    class FakeEmbeddings:
        def create(self, model, input, extra_body=None):
            calls["extra_body"] = extra_body
            calls["input"] = input
            return SimpleNamespace(data=[SimpleNamespace(embedding=[1.0]) for _ in input])

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            self.embeddings = FakeEmbeddings()

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)

    embed_texts("key", "embed-model", ["token ghp_abcdef123456 here"],
                base_url="https://openrouter.ai/api/v1")
    assert calls["extra_body"] == {"provider": {"data_collection": "deny"}}
    assert "ghp_abcdef123456" not in calls["input"][0]


def test_stream_answer_openrouter_denies_training(monkeypatch):
    calls = {}

    class FakeCompletions:
        def create(self, model, messages, extra_body=None, **_kwargs):
            calls["extra_body"] = extra_body
            calls["messages"] = messages
            return iter([SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content="hi"))])])

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)

    out = list(stream_answer(
        "key", "model", [{"role": "user", "content": "hello sk-or-v1-abcdef123456"}],
        base_url="https://openrouter.ai/api/v1",
    ))
    assert out == ["hi"]
    assert calls["extra_body"] == {"provider": {"data_collection": "deny"}}
    assert "sk-or-v1-abcdef123456" not in calls["messages"][0]["content"]


def test_stream_answer_deny_training_error_is_actionable(monkeypatch):
    class FakeCompletions:
        def create(self, model, messages, extra_body=None, **_kwargs):
            raise RuntimeError("404: No endpoints found matching your data policy")

    class FakeOpenAI:
        def __init__(self, base_url, api_key):
            self.chat = SimpleNamespace(completions=FakeCompletions())

    fake = types.ModuleType("openai")
    fake.OpenAI = FakeOpenAI
    monkeypatch.setitem(sys.modules, "openai", fake)

    import pytest

    with pytest.raises(RuntimeError, match="Block training.*Unticked|Unticked.*Block training"):
        list(stream_answer(
            "key", "model", [{"role": "user", "content": "hi"}],
            base_url="https://openrouter.ai/api/v1",
        ))
