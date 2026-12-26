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
        def __init__(self, base_url=None, api_key=None, **_kwargs):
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
        def __init__(self, base_url=None, api_key=None, **_kwargs):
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
        def __init__(self, base_url=None, api_key=None, **_kwargs):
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
        def __init__(self, base_url=None, api_key=None, **_kwargs):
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


def _fake_langchain(monkeypatch, chat_cls, module_name):
    """Install fake langchain_core.messages + one provider package."""
    core = types.ModuleType("langchain_core")
    messages_mod = types.ModuleType("langchain_core.messages")

    class _Msg:
        def __init__(self, content=""):
            self.content = content

    class SystemMessage(_Msg):
        pass

    class HumanMessage(_Msg):
        pass

    class AIMessage(_Msg):
        pass

    messages_mod.SystemMessage = SystemMessage
    messages_mod.HumanMessage = HumanMessage
    messages_mod.AIMessage = AIMessage
    core.messages = messages_mod
    provider_mod = types.ModuleType(module_name)
    monkeypatch.setitem(sys.modules, "langchain_core", core)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", messages_mod)
    monkeypatch.setitem(sys.modules, module_name, provider_mod)
    return SystemMessage, HumanMessage


def test_langchain_providers_registered():
    from llm import PROVIDERS, langchain_kind

    assert langchain_kind("Anthropic (Claude)") == "anthropic"
    assert langchain_kind("Google Gemini") == "google"
    assert PROVIDERS["Anthropic (Claude)"]["env"] == "ANTHROPIC_API_KEY"
    assert PROVIDERS["Google Gemini"]["env"] == "GOOGLE_API_KEY"
    # OpenAI-compatible presets stay on the openai SDK path.
    assert langchain_kind("OpenRouter") is None
    assert PROVIDERS["xAI"]["base_url"] == "https://api.x.ai/v1"


def test_stream_answer_via_langchain_anthropic(monkeypatch):
    calls = {}

    class FakeChatAnthropic:
        def __init__(self, model, api_key, temperature=0.0, max_tokens=None, **_kwargs):
            calls["model"] = model
            calls["api_key"] = api_key

        def stream(self, messages):
            calls["messages"] = messages
            yield SimpleNamespace(content="Hello ")
            yield SimpleNamespace(content="world")

    _sys, _human = _fake_langchain(monkeypatch, FakeChatAnthropic, "langchain_anthropic")
    sys.modules["langchain_anthropic"].ChatAnthropic = FakeChatAnthropic

    out = list(stream_answer(
        "claude-key", "claude-sonnet-4-5",
        [{"role": "system", "content": "Be brief."},
         {"role": "user", "content": "hi sk-or-v1-abcdef123456"}],
        provider="Anthropic (Claude)",
    ))

    assert "".join(out) == "Hello world"
    assert calls["model"] == "claude-sonnet-4-5"
    assert isinstance(calls["messages"][0], _sys)
    assert "sk-or-v1-abcdef123456" not in calls["messages"][1].content


def test_rewrite_question_via_langchain_google(monkeypatch):
    import json

    class FakeChatGoogleGenerativeAI:
        def __init__(self, model, google_api_key, temperature=0.0, max_output_tokens=None, **_kwargs):
            pass

        def invoke(self, messages):
            return SimpleNamespace(content=json.dumps({
                "standalone_query": "What is the leave policy?",
                "intent": "qa",
                "query_variants": ["leave policy"],
            }))

    _fake_langchain(monkeypatch, FakeChatGoogleGenerativeAI, "langchain_google_genai")
    sys.modules["langchain_google_genai"].ChatGoogleGenerativeAI = FakeChatGoogleGenerativeAI

    from llm import rewrite_question

    result = rewrite_question(
        "what is teh leave polcy", [], "gemini-key", "gemini-3.8-flash",
        provider="Google Gemini",
    )
    assert result["standalone_query"] == "What is the leave policy?"
    assert result["intent"] == "qa"


def test_stream_answer_google_thinking_level_fallback(monkeypatch):
    attempts = []

    class FakeChatGoogleGenerativeAI:
        def __init__(self, model, google_api_key, **kwargs):
            attempts.append(kwargs.get("reasoning_effort"))
            self._effort = kwargs.get("reasoning_effort")

        def stream(self, messages):
            if self._effort:
                raise RuntimeError("Thinking level LOW is not supported for this model.")
            yield SimpleNamespace(content="recovered")

    _fake_langchain(monkeypatch, FakeChatGoogleGenerativeAI, "langchain_google_genai")
    sys.modules["langchain_google_genai"].ChatGoogleGenerativeAI = FakeChatGoogleGenerativeAI

    out = list(stream_answer(
        "key", "gemini-3.8-flash", [{"role": "user", "content": "hi"}],
        provider="Google Gemini",
    ))
    assert "".join(out) == "recovered"
    assert attempts[0] == "low" and attempts[1] is None


def test_langchain_missing_install_is_actionable(monkeypatch):
    monkeypatch.setitem(sys.modules, "langchain_anthropic", None)
    monkeypatch.setitem(sys.modules, "langchain_core", None)
    monkeypatch.setitem(sys.modules, "langchain_core.messages", None)

    import pytest

    with pytest.raises(RuntimeError, match="pip install -r requirements.txt"):
        list(stream_answer(
            "key", "claude-sonnet-4-5", [{"role": "user", "content": "hi"}],
            provider="Anthropic (Claude)",
        ))
