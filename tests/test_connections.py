"""Provider scenarios against a real local HTTP server, through the real SDK."""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import llm
from llm import LLMError, check_connection, generate_answer, rewrite_question, stream_answer
from retrieval import BM25Index, Chunk

ASK = [{"role": "user", "content": "hi"}]
ERRORS = {
    "retired": (404, "The model `retired` does not exist or you do not have access to it."),
    "bad-key": (401, "Invalid API Key gsk_secretsecret123"),
    "limited": (429, "Rate limit reached"),
    "no-credit": (402, "Insufficient credits"),
    "broken": (503, "Service unavailable"),
}


class Handler(BaseHTTPRequestHandler):
    seen: list = []

    def log_message(self, *_args):
        pass

    def _json(self, status, body):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self._json(200, {"object": "list", "data": [{"id": "good", "object": "model"}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Handler.seen.append(body)
        model = body["model"]
        if model in ERRORS:
            status, message = ERRORS[model]
            return self._json(status, {"error": {"message": message}})
        for option in ("temperature", "max_tokens", "reasoning_effort"):
            if model == f"no-{option}" and option in body:
                hint = " Use max_completion_tokens." if option == "max_tokens" else ""
                return self._json(400, {"error": {"message": f"Unsupported parameter: {option}.{hint}"}})
        if not body.get("stream"):
            if model == "slow":
                time.sleep(3)
            content = '```json\n{"standalone_query": "json dumps", "intent": "qa", "query_variants": ["dumps"]}\n```'
            return self._json(200, {
                "id": "x", "object": "chat.completion", "created": 0, "model": model,
                "choices": [{"index": 0, "finish_reason": "stop",
                             "message": {"role": "assistant", "content": content}}],
            })
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            if model == "slow":  # what OpenRouter does while a request queues
                for _ in range(40):
                    self.wfile.write(b": PROCESSING\n\n")
                    self.wfile.flush()
                    time.sleep(0.1)
            pieces = {"empty": [], "thinker": ["<thi", "nk>secret plan</th", "ink>\n", "Hello", " world"]}
            for piece in pieces.get(model, ["Hello", " world"]):
                chunk = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": model,
                         "choices": [{"index": 0, "delta": {"content": piece}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                if model == "stalls":
                    time.sleep(3)
            self.wfile.write(b"data: [DONE]\n\n")
        except (BrokenPipeError, ConnectionResetError):
            pass


@pytest.fixture
def server(monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    httpd.daemon_threads = True
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    Handler.seen = []
    url = f"http://127.0.0.1:{httpd.server_port}/v1"
    monkeypatch.setitem(llm.PROVIDERS, "Mock", {
        "base_url": url, "model": "good", "env": "MOCK_API_KEY", "local": False, "fallbacks": ["good"],
    })
    monkeypatch.setattr(llm, "LOCAL_FIRST_TOKEN_TIMEOUT", 0.5)
    yield url
    httpd.shutdown()


def ask(url, model, **kwargs):
    return "".join(stream_answer("key", model, ASK, url, provider="Mock", **kwargs))


@pytest.mark.parametrize("model", ["good", "thinker", "no-temperature", "no-max_tokens"])
def test_answers_and_adapts_to_model_settings(server, model):
    assert ask(server, model) == "Hello world"


@pytest.mark.parametrize("model, kind", [
    ("retired", "model"), ("bad-key", "auth"), ("limited", "rate_limit"),
    ("no-credit", "credit"), ("broken", "server"), ("empty", "empty"),
])
def test_failures_are_classified_without_leaking_keys(server, model, kind):
    with pytest.raises(LLMError) as caught:
        ask(server, model)
    assert caught.value.kind == kind
    assert "gsk_" not in str(caught.value)


def test_slow_model_is_abandoned_despite_keepalives(server):
    waits = []
    started = time.monotonic()
    with pytest.raises(LLMError) as caught:
        ask(server, "slow", first_token_timeout=1.3, on_wait=waits.append)
    assert caught.value.kind == "timeout"
    assert time.monotonic() - started < 2
    assert waits


def test_stall_after_first_words_is_detected(server, monkeypatch):
    monkeypatch.setattr(llm, "STALL_TIMEOUT", 0.5)
    with pytest.raises(LLMError) as caught:
        ask(server, "stalls")
    assert caught.value.kind == "timeout"


@pytest.mark.parametrize("model", ["retired", "limited", "broken", "empty", "slow"])
def test_switches_to_working_model(server, model):
    switches = []
    text = "".join(generate_answer(
        "key", model, ASK, server, provider="Mock",
        on_switch=lambda *args: switches.append(args[:2]),
    ))
    assert text == "Hello world"
    assert switches == [(model, "good")]


def test_no_switch_for_bad_key_or_when_disabled(server):
    for model, allow in (("bad-key", True), ("retired", False)):
        Handler.seen = []
        with pytest.raises(LLMError):
            list(generate_answer("key", model, ASK, server, provider="Mock", allow_fallback=allow))
        assert len(Handler.seen) == 1


def test_provider_not_running():
    with pytest.raises(LLMError) as caught:
        list(stream_answer("local", "m", ASK, "http://127.0.0.1:9/v1", provider="Ollama (local)"))
    assert caught.value.kind == "network"
    assert "not running" in str(caught.value)


def test_check_connection_lists_usable_models(server):
    assert check_connection("Mock", "key", server, "good")["ok"]
    report = check_connection("Mock", "key", server, "retired")
    assert not report["ok"] and report["models"] == ["good"]


def test_rewrite_reads_fenced_json_and_has_a_deadline(server):
    history = [{"role": "user", "content": "What does json dumps do?"}]
    result = rewrite_question("explain it", history, "key", "good", server, provider="Mock")
    assert result["standalone_query"] == "json dumps" and result["rewritten"]

    started = time.monotonic()
    result = rewrite_question("explain it", history, "key", "slow", server, provider="Mock", timeout=0.5)
    assert time.monotonic() - started < 1.5
    assert result["standalone_query"] == "What does json dumps do? explain it"


# --- settings and security ---------------------------------------------------

def test_request_options_per_provider():
    options = llm.request_options("https://api.openai.com/v1", "gpt-6-luna")
    assert "temperature" not in options and options["reasoning_effort"] == "low"
    options = llm.request_options("https://openrouter.ai/api/v1", "openrouter/free")
    assert options["extra_body"]["provider"] == {"data_collection": "deny"}
    options = llm.request_options("https://api.groq.com/openai/v1", "openai/gpt-oss-120b")
    assert options["reasoning_effort"] == "low"


def test_privacy_routing_survives_option_retry():
    class Rejected(Exception):
        status_code = 400

    options = llm.request_options("https://openrouter.ai/api/v1", "m")
    trimmed = llm._without_rejected_option(options, Rejected("reasoning is not supported"))
    assert trimmed["extra_body"] == {"provider": {"data_collection": "deny"}}


def test_claude_models_get_supported_settings():
    pytest.importorskip("langchain_anthropic")
    for model in ("claude-haiku-5-5", "claude-sonnet-5-6", "claude-haiku-4-5"):
        payload = llm._build_langchain_chat("anthropic", "x", model)._get_request_payload([("user", "hi")])
        sent = json.dumps(payload)
        assert ("temperature" in sent) == model.endswith("4-5")


def test_server_key_only_goes_to_the_providers_own_address(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "server-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    resolve = llm.resolve_api_key
    assert resolve("", "OpenAI", "https://api.openai.com/v1/") == "server-key"
    assert resolve("", "OpenAI", "https://evil.example/v1") is None
    assert resolve("", "Custom", "https://evil.example/v1") is None
    assert resolve("mine", "Custom", "https://other.example/v1") == "mine"
    assert resolve("", "Ollama (local)", "http://localhost:11434/v1") == "local"


@pytest.mark.parametrize("url, ok", [
    ("https://api.example.com/v1", True), ("http://localhost:11434/v1", True),
    ("http://192.168.1.20:1234/v1", True), ("http://api.example.com/v1", False),
    ("http://169.254.169.254/latest", False), ("", False), ("file:///etc/passwd", False),
])
def test_base_url_check(url, ok):
    assert (llm.check_base_url("Custom", url) is None) == ok


def test_paid_openrouter_model_is_not_replaced_by_a_free_one():
    assert llm.model_chain("OpenRouter", "some/paid-model") == ["some/paid-model"]
    assert len(llm.model_chain("OpenRouter", "openrouter/free")) > 1


def test_answer_markup_is_inert():
    from text_utils import format_citations

    shown = format_citations(
        "Hi <img src=x onerror=a()> ![p](https://evil.example/?q=1) ``<img src=y>` \\`<b>\\` "
        "`List<int>` $a<b$ [doc.pdf, Page 2]"
    )
    assert "<img" not in shown and "![" not in shown and "<b>" not in shown
    assert "`List<int>`" in shown and "$a< b$" in shown
    assert '<span class="cite-pill">[doc.pdf, Page 2]</span>' in shown


def test_follow_up_reaches_the_answer_model():
    chunk = Chunk("text", "a.pdf", 1)
    sent = llm.build_messages("explain it", [(chunk, 1.0)], [chunk], standalone="explain json dumps")
    assert "explain json dumps" in sent[1]["content"]


def test_plan_query_with_history():
    index = BM25Index.build([Chunk("json dumps converts python objects into text strings", "d", 1)])
    history = [{"role": "user", "content": "x"}]
    long_question = "Which python objects does json dumps convert into text strings?"
    assert llm.plan_query(long_question, history, index)["intent"] == "qa"
    assert llm.plan_query("what about json dumps python objects text strings", history, index) is None
    assert llm.heuristic_intent("How many leave days does the document allow?") == "qa"
    assert llm.heuristic_intent("How many pages are indexed?") == "metadata"


# --- whole app ---------------------------------------------------------------

@pytest.fixture
def run_app(server, tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import storage
    from storage import AppState, save_state

    root = Path(__file__).resolve().parents[1]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MOCK_API_KEY", "key")
    store = tmp_path / "store.json"
    chunks = [Chunk("json dumps converts python objects into text strings", "guide.txt", 1)]
    save_state(AppState(chunks=chunks, index=BM25Index.build(chunks)), path=store)

    def start(model):
        app = AppTest.from_file(str(root / "app.py"), default_timeout=30)
        app.session_state["workspace_token"] = "0" * storage.WORKSPACE_TOKEN_CHARS
        app.session_state["workspace_path"] = str(store)
        app.run()
        next(b for b in app.selectbox if b.label == "Provider").select("Mock").run()
        next(t for t in app.text_input if t.label == "Model").set_value(model).run()
        return app

    start.store = store
    return start


def last_message(store):
    return json.loads(store.read_text())["messages"][-1]


def test_app_recovers_from_a_retired_model(run_app):
    app = run_app("retired")
    app.chat_input[0].set_value("Which python objects does json dumps convert into strings?").run()
    assert not app.exception
    assert last_message(run_app.store)["content"] == "Hello world"
    assert any("Answered by good" in c.value for c in app.caption)
    assert run_app.store.stat().st_mode & 0o077 == 0


def test_app_shows_a_clear_error_for_a_bad_key(run_app):
    app = run_app("bad-key")
    app.chat_input[0].set_value("Which python objects does json dumps convert into strings?").run()
    assert not app.exception
    assert last_message(run_app.store)["is_error"]
    assert any("rejected the API key" in w.value for w in app.warning)


def test_app_answers_file_questions_without_a_model(run_app):
    app = run_app("good")
    Handler.seen = []
    app.chat_input[0].set_value("How many pages are indexed?").run()
    assert not app.exception
    assert "guide.txt: 1 page, 1 chunk" in last_message(run_app.store)["content"]
    assert Handler.seen == []
