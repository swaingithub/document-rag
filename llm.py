"""LLM providers, prompts, query planning and grounded message building."""

from __future__ import annotations

import difflib
import ipaddress
import json
import os
import queue
import re
import threading
import time
from urllib.parse import urlparse

from language import asks_for_summary, script_name, scripts_in, words
from retrieval import BM25Index, Chunk
from text_utils import FALLBACK_ANSWER


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_MODEL = "openrouter/free"

# "fallbacks" are tried, with the same key and provider, when a model is retired,
# rate-limited, too slow or returns nothing. Documents never move to another
# provider automatically. Model IDs last checked 2026-12-26.
PROVIDERS: dict[str, dict] = {
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free",
        "fallbacks": ["google/gemma-4-26b-a4b-it:free", "nvidia/nemotron-3.5-lightning:free"],
        "env": "OPENROUTER_API_KEY",
        "local": False,
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-6-luna",
        "env": "OPENAI_API_KEY",
        "local": False,
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "openai/gpt-oss-120b",
        "fallbacks": ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"],
        # What the free plan allows each model, read in December 2026. Groq
        # lists more models, but those check text or are too small for passages.
        "about": {
            "openai/gpt-oss-120b": ("200K/day", "Best answers."),
            "openai/gpt-oss-20b": ("200K/day", "Smaller and faster."),
            "qwen/qwen3.8-27b": ("200K/day", "Medium size."),
        },
        "free_day": (100, 200_000),  # requests and tokens of each model
        "limit": "Groq's free plan: 200,000 tokens and 100 requests a day.",
        "limits": "Groq's free plan allows each model 200,000 tokens and 100 requests a day, and "
                  "8,000 tokens a minute, for everyone who uses the same Groq account. When one "
                  "model is used up, the app goes on with the next.",
        "env": "GROQ_API_KEY",
        "local": False,
    },
    "Together AI": {
        "base_url": "https://api.together.xyz/v1",
        "model": "zai-org/GLM-5.3-Flash",
        "fallbacks": ["Qwen/Qwen3.5-9B"],
        "env": "TOGETHER_API_KEY",
        "local": False,
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-flash",
        "env": "DEEPSEEK_API_KEY",
        "local": False,
    },
    "Mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "model": "mistral-small-latest",
        "env": "MISTRAL_API_KEY",
        "local": False,
    },
    "xAI": {
        "base_url": "https://api.x.ai/v1",
        "model": "grok-4.20-0309-non-reasoning",
        "env": "XAI_API_KEY",
        "local": False,
    },
    "Fireworks AI": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "model": "accounts/fireworks/models/glm-5p3-flash",
        "env": "FIREWORKS_API_KEY",
        "local": False,
    },
    "Cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "model": "gpt-oss-120b",
        "fallbacks": ["qwen-3.8-27b"],
        "env": "CEREBRAS_API_KEY",
        "local": False,
    },
    # Non-OpenAI-compatible providers connect through LangChain instead of
    # the openai SDK. They need the optional extras (see
    # requirements-langchain.txt); the default providers above do not.
    "Anthropic (Claude)": {
        "base_url": "",
        "model": "claude-haiku-5-5",
        "env": "ANTHROPIC_API_KEY",
        "local": False,
        "langchain": "anthropic",
    },
    "Google Gemini": {
        "base_url": "",
        "model": "gemini-3.5-flash-lite",
        "fallbacks": ["gemini-3.8-flash"],
        "env": "GOOGLE_API_KEY",
        "local": False,
        "langchain": "google",
    },
    "Ollama (local)": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen3:8b",
        "env": "OLLAMA_API_KEY",
        "local": True,
    },
    "LM Studio (local)": {
        "base_url": "http://localhost:1234/v1",
        "model": "local-model",
        "env": "LMSTUDIO_API_KEY",
        "local": True,
    },
    "Custom": {
        "base_url": "",
        "model": "",
        "env": "OPENAI_API_KEY",
        "local": False,
    },
}

MAX_CONTEXT_CHARS = 1600

# Reasoning models spend hidden "thinking" tokens from this same budget, so a
# small cap makes them return an empty answer.
MAX_ANSWER_TOKENS = 3000

REWRITE_MAX_TOKENS = 1000

# Seconds to wait before giving up. A model with a fallback gets less time.
FIRST_TOKEN_TIMEOUT = 20.0
LAST_MODEL_TIMEOUT = 45.0
LOCAL_FIRST_TOKEN_TIMEOUT = 180.0  # local models may need to load from disk
STALL_TIMEOUT = 30.0
REWRITE_TIMEOUT = 6.0
QUERY_EMBED_TIMEOUT = 5.0

REWRITE_HISTORY_CHARS = 400

SYSTEM_PROMPT = f"""You are a document question-answering assistant. Answer strictly from the CONTEXT supplied by the user.

Rules:
1. Use ONLY the CONTEXT. Do not use outside knowledge and do not guess.
2. After every claim, add an inline citation in the exact format [Filename, Page X], taking the filename and page number from the context headers.
3. If the CONTEXT does not contain the answer, reply only with: {FALLBACK_ANSWER}
4. If sources disagree, say so and cite both.
5. Answer in the language of the QUESTION, even when the CONTEXT is in another language. Citations stay exactly as in rule 2: the filename unchanged, the English word Page, and the digits 0-9.
6. A line that starts with "Section:" says which part of the document the text below it is from. Use its terms to name what the QUESTION describes.
7. Some CONTEXT comes from PDFs with wrong gaps inside words. Read over them and write the words correctly.

"""

SHORT_STYLE = """Answer style (short and scannable):
- Start directly with the answer in the first sentence. Never restate the question or add filler.
- Use clean bullet points with **bold lead-ins** for key concepts, steps, or comparisons.
- Use short, natural paragraphs (2-3 sentences max) and Markdown tables when comparing multiple items.
- Write clearly in your own words; use brief quotes only when exact phrasing matters."""

DETAILED_STYLE = """Answer style (complete and clear):
- Never restate the question. Use plain words and short sentences, as if you explain it to a colleague who is new to the subject. Explain a difficult term when the CONTEXT does.
- Use everything in the CONTEXT that belongs to the QUESTION, and leave out what doesn't.
- Use **bold** for what matters most, and Markdown tables, lists and ### headings where they make it easier to read.
- Finish an answer of several parts with one line that starts with "**In short:**".
- The length follows the question and the CONTEXT: a fact takes a few sentences, an explanation usually 150 to 400 words. Never fill up with repetition, general knowledge or guesses."""

REWRITE_SYSTEM_PROMPT = """You are a query intelligence assistant. Given a conversation history and a new user question, produce a JSON object with:
1. "standalone_query": a typo-corrected, self-contained search query that resolves pronouns and follow-ups (e.g., "explain the second one" -> "explain Experienced Artist in the music analogy").
2. "intent": one of "metadata", "summary", or "qa".
   - "metadata": questions about document inventory, page counts, file names, total chunks.
   - "summary": requests to summarize, overview, or key topics of the documents.
   - "qa": standard analytical questions about document content.
3. "query_variants": 2-3 concise keyword/synonym variations of standalone_query to improve keyword recall.

Respond ONLY with valid JSON, no markdown fences, no extra text."""

MISSING_KEY_ERROR = "Missing API key. Add it under AI model or set the provider's API key environment variable."

# --- Privacy safeguards for text sent to third-party models -----------------
# Stored documents are never altered; redaction applies only to the copy
# transmitted to an LLM/embedding provider.

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)
_SECRET_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bsk-(?:or-v1-)?[A-Za-z0-9_-]{8,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:gsk_|xai-|csk-|fw_|tgp_v1_)[A-Za-z0-9_-]{8,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\bAIza[A-Za-z0-9_-]{20,}"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9_]{8,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{8,}"), "[REDACTED_TOKEN]"),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    (re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{8,}"), "Bearer [REDACTED]"),
    (
        re.compile(
            r"\b(password|passwd|pwd|secret|api[_-]?key|access[_-]?token|client[_-]?secret)\b"
            r"(\s*[:=]\s*)[\"']?[^\s\"']{4,}",
            re.IGNORECASE,
        ),
        r"\1\2[REDACTED]",
    ),
]


def redact_secrets(text: str) -> str:
    """Replace obvious credentials in text about to be sent to a model."""
    redacted = _PRIVATE_KEY_RE.sub("[REDACTED_PRIVATE_KEY]", text or "")
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


# As ``deny_training``: not only no training, but hosts that keep nothing.
STRICT = "strict"


def privacy_extra_body(base_url: str, *, deny_training: bool | str = True) -> dict:
    """OpenRouter provider routing that refuses providers which train on prompts.

    Returns {} for non-OpenRouter endpoints (their APIs have different
    terms and may reject unknown fields) or when the user opts out, so
    callers can pass the result as extra_body only when non-empty.
    """
    if not deny_training:
        return {}
    strict = deny_training == STRICT
    host = (urlparse(base_url or "").hostname or "").lower()
    if host != "openrouter.ai" and not host.endswith(".openrouter.ai"):
        return {}
    return {"provider": {"data_collection": "deny", **({"zdr": True} if strict else {})}}


def get_api_key(sidebar_value: str | None, env_name: str = "OPENROUTER_API_KEY") -> str | None:
    key = (sidebar_value or "").strip() or os.environ.get(env_name, "").strip()
    return key or None


def is_local_url(base_url: str) -> bool:
    """True for this machine or a private network address (Ollama, LM Studio)."""
    host = (urlparse(base_url or "").hostname or "").lower()
    if host == "localhost" or host.endswith((".localhost", ".local")):
        return True
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    # Link-local covers cloud metadata services (169.254.169.254): never allowed.
    return (address.is_loopback or address.is_private) and not address.is_link_local


def check_base_url(provider: str, base_url: str) -> str | None:
    """Return a problem with the endpoint, or None when it is safe to call."""
    if langchain_kind(provider):
        return None
    parsed = urlparse((base_url or "").strip())
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return "Enter a full Base URL, for example https://api.example.com/v1."
    if parsed.scheme == "http" and not is_local_url(base_url):
        return "Use an https:// Base URL: http would send your key and documents unencrypted."
    return None


def server_key_allowed(provider: str, base_url: str) -> bool:
    """Whether a key stored on the server may be sent to this endpoint.

    Visitors can edit the Base URL, so a stored key only goes to the
    provider's own address. Otherwise anyone could point it at their server
    and collect the key.
    """
    if langchain_kind(provider):
        return True
    trusted = PROVIDERS.get(provider, {}).get("base_url") or os.environ.get("OPENAI_BASE_URL", "")
    return bool(trusted) and (base_url or "").strip().rstrip("/") == trusted.rstrip("/")


def resolve_api_key(
    typed: str | None, provider: str, base_url: str, get_secret=lambda _name: None
) -> str | None:
    """Typed key first, then the server's key when the endpoint is trusted."""
    preset = PROVIDERS[provider]
    if (typed or "").strip():
        return typed.strip()
    if server_key_allowed(provider, base_url):
        key = get_api_key(None, preset["env"]) or get_secret(preset["env"])
        if key:
            return key
    # Local providers (Ollama, LM Studio) accept any non-empty key.
    return "local" if preset["local"] else None


# --- Errors ------------------------------------------------------------------

class LLMError(RuntimeError):
    """A model request failed; the message is safe to show to the user."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


# Another model on the same provider may still work after these.
RETRYABLE_KINDS = frozenset({"model", "rate_limit", "timeout", "server", "empty", "privacy"})


def _status_code(exc: Exception) -> int | None:
    for name in ("status_code", "code"):
        value = getattr(exc, name, None)
        if isinstance(value, int):
            return value
    match = re.search(r"\b(4\d\d|5\d\d)\b", str(exc)[:200])
    return int(match.group(1)) if match else None


def explain_error(exc: Exception, provider: str = "", model: str = "") -> LLMError:
    """Turn any SDK exception into a short, key-free, actionable LLMError."""
    if isinstance(exc, LLMError):
        return exc
    # Some providers (xAI) put the reason only in the response body.
    body = getattr(exc, "body", None)
    detail = str(exc) if not body or str(body) in str(exc) else f"{exc} {body}"
    raw = redact_secrets(detail)
    low = raw.lower()
    status = _status_code(exc)
    name = provider or "The provider"
    if LANGCHAIN_INSTALL_HINT in raw:
        return LLMError("setup", raw)
    if "data policy" in low or "no endpoints found" in low:
        return LLMError("privacy", (
            f"No OpenRouter host offers {model or 'this model'} without training on "
            "prompts ('Block training' is on). Choose another model, or untick "
            "'Block training (OpenRouter)' under AI model if your documents are not private."
        ))
    if status == 401 or "api key not valid" in low or "invalid api key" in low or "incorrect api key" in low or "api_key_invalid" in low:
        return LLMError("auth", f"{name} rejected the API key. Check that it is complete and belongs to {name}.")
    if status == 402 or "credit balance" in low or "insufficient" in low and "quota" in low:
        return LLMError("credit", f"This {name} account has no credit left for {model or 'this model'}.")
    if status == 404 or "model_not_found" in low or "does not exist" in low or "decommissioned" in low:
        return LLMError("model", (
            f"{name} has no model called '{model}', or your key cannot use it. "
            "Use 'Test connection' under AI model to see the models you can use."
        ))
    if status == 403:
        return LLMError("auth", f"{name} refused access. This key may not be allowed to use {model or 'this model'}.")
    if status == 429:
        return LLMError("rate_limit", f"{name}'s usage limit was reached. Wait a minute, or choose another model.")
    if status == 413 or "context length" in low or "too large" in low:
        return LLMError("too_large", f"The request is too large for {model or 'this model'} or your {name} plan.")
    if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower() or "timed out" in low:
        return LLMError("timeout", f"{model or name} took too long to answer.")
    if "connection" in type(exc).__name__.lower() or "connection" in low:
        if PROVIDERS.get(provider, {}).get("local"):
            return LLMError("network", f"{name} is not running. Start it on this computer, then try again.")
        return LLMError("network", f"Could not reach {name}. Check your internet connection and the Base URL.")
    if status and status >= 500:
        return LLMError("server", f"{name} is having problems right now (error {status}).")
    return LLMError("other", raw[:300] or type(exc).__name__)


# --- Optional LangChain connectivity -----------------------------------------
# Providers whose preset carries "langchain" (Anthropic, Google Gemini) are
# not OpenAI-compatible, so chat/rewrite/embeddings go through LangChain's
# provider packages instead of the openai SDK. LangChain is optional: it is
# imported lazily, and the default OpenAI-compatible path never touches it.

LANGCHAIN_INSTALL_HINT = (
    "This provider connects via LangChain, which is not installed. "
    "Install dependencies with: pip install -r requirements.txt"
)


def langchain_kind(provider: str = "") -> str | None:
    """LangChain backend for a PROVIDERS name, or None for the openai SDK path."""
    preset = PROVIDERS.get(provider or "", {})
    return preset.get("langchain")


def _build_langchain_chat(
    kind: str,
    api_key: str,
    model: str,
    use_low_thinking: bool = True,
    max_tokens: int = MAX_ANSWER_TOKENS,
):
    # Bounded calls: default SDK retries (6x) with backoff on throttling can
    # silently eat many minutes, so retries are left to the model fallback.
    # Gemini 3.x thinks before emitting visible tokens (TTFT was ~386s at the
    # default level, while MINIMAL is rejected with INVALID_ARGUMENT), so ask
    # for LOW thinking and let callers fall back to no thinking level if the
    # model rejects it.
    try:
        if kind == "anthropic":
            from langchain_anthropic import ChatAnthropic

            kwargs = dict(
                model=model, api_key=api_key, max_tokens=max_tokens,
                timeout=60.0, max_retries=0,
            )
            # Current Claude models reject temperature and take an effort
            # level instead; the 4.5 generation is the other way round.
            if re.search(r"-4-5\b", model):
                kwargs["temperature"] = 0.0
            elif use_low_thinking:
                kwargs["effort"] = "low"
            return ChatAnthropic(**kwargs)
        if kind == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs = dict(
                model=model, google_api_key=api_key, temperature=0.0,
                max_output_tokens=max_tokens, timeout=60.0, max_retries=1,
            )
            if use_low_thinking:
                try:
                    return ChatGoogleGenerativeAI(**kwargs, reasoning_effort="low")
                except Exception:
                    pass  # older langchain-google-genai without reasoning_effort
            return ChatGoogleGenerativeAI(**kwargs)
    except ImportError as exc:
        raise RuntimeError(LANGCHAIN_INSTALL_HINT) from exc
    raise ValueError(f"Unknown LangChain provider kind: {kind!r}")


def _rejects_effort(exc: Exception) -> bool:
    """The model refused the low-thinking setting, so retry without it."""
    text = str(exc).lower()
    return "thinking level" in text or "thinking_level" in text or "effort" in text


def _to_langchain_messages(messages: list[dict]) -> list:
    try:
        from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
    except ImportError as exc:
        raise RuntimeError(LANGCHAIN_INSTALL_HINT) from exc

    kind_map = {"system": SystemMessage, "assistant": AIMessage, "user": HumanMessage}
    converted = []
    for message in messages:
        cls = kind_map.get(message.get("role", "user"), HumanMessage)
        converted.append(cls(content=message.get("content", "")))
    return converted


def _lc_content_text(content) -> str:
    """Flatten a LangChain message.content (str or list of content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                parts.append(str(block.get("text", "")))
            else:
                parts.append(str(getattr(block, "text", "") or ""))
        return "".join(parts)
    return str(content or "")

# --- OpenAI-compatible connectivity ------------------------------------------

_HTTP_CLIENT = None
_HTTP_LOCK = threading.Lock()


def _openai_client(api_key: str, base_url: str):
    """SDK client on a shared connection pool.

    The pool skips a new TLS handshake per call. It holds no credentials:
    each client adds its own key to its own requests.
    """
    import openai

    global _HTTP_CLIENT
    kwargs = {}
    factory = getattr(openai, "DefaultHttpxClient", None)
    if factory is not None:
        with _HTTP_LOCK:
            if _HTTP_CLIENT is None:
                _HTTP_CLIENT = factory()
        kwargs["http_client"] = _HTTP_CLIENT
    return openai.OpenAI(
        base_url=base_url, api_key=api_key, timeout=60.0, max_retries=0, **kwargs
    )


def request_options(
    base_url: str, model: str, *, deny_training: bool = True,
    max_tokens: int = MAX_ANSWER_TOKENS,
) -> dict:
    """Per-provider settings that keep hidden reasoning short, so answers start fast."""
    parsed = urlparse(base_url or "")
    host = (parsed.hostname or "").lower()
    name = (model or "").lower()
    if host == "api.openai.com" and re.match(r"(o\d|gpt-[5-9])", name):
        # Reasoning models reject max_tokens and temperature.
        return {"max_completion_tokens": max_tokens, "reasoning_effort": "low"}
    options: dict = {"temperature": 0.0, "max_tokens": max_tokens}
    extra = dict(privacy_extra_body(base_url, deny_training=deny_training))
    if host == "openrouter.ai" or host.endswith(".openrouter.ai"):
        extra["reasoning"] = {"effort": "low"}
    elif host == "api.deepseek.com":
        extra["thinking"] = {"type": "disabled"}
    elif "gpt-oss" in name:
        options["reasoning_effort"] = "low"
    elif host == "api.groq.com" and "qwen3" in name:
        options["reasoning_effort"] = "none"
    elif parsed.port == 11434:  # Ollama
        options["reasoning_effort"] = "none"
    if extra:
        options["extra_body"] = extra
    return options


def _without_rejected_option(options: dict, exc: Exception) -> dict | None:
    """Drop the one setting a model complained about; None if it was not that."""
    if _status_code(exc) not in (400, 422):
        return None
    text = str(exc).lower()
    trimmed = dict(options)
    if "max_completion_tokens" in text and "max_tokens" in trimmed:
        trimmed["max_completion_tokens"] = trimmed.pop("max_tokens")
        return trimmed
    for key in ("temperature", "reasoning_effort", "max_completion_tokens", "max_tokens"):
        if key in trimmed and key in text:
            del trimmed[key]
            return trimmed
    if "reasoning" in text or "thinking" in text:
        extra = dict(trimmed.get("extra_body") or {})
        if extra.pop("reasoning", None) or extra.pop("thinking", None):
            # The privacy routing in extra_body is always kept.
            trimmed.pop("extra_body")
            if extra:
                trimmed["extra_body"] = extra
            return trimmed
        if trimmed.pop("reasoning_effort", None):
            return trimmed
    return None


def _create_completion(client, model: str, messages: list[dict], options: dict, **kwargs):
    while True:
        try:
            return client.chat.completions.create(
                model=model, messages=messages, **options, **kwargs
            )
        except Exception as exc:
            options = _without_rejected_option(options, exc)
            if options is None:
                raise


def run_with_deadline(work, seconds: float):
    """Run a blocking call, giving up (TimeoutError) after ``seconds``."""
    box: queue.Queue = queue.Queue()

    def target() -> None:
        try:
            box.put((work(), None))
        except BaseException as exc:
            box.put((None, exc))

    threading.Thread(target=target, daemon=True).start()
    try:
        value, error = box.get(timeout=seconds)
    except queue.Empty:
        raise TimeoutError(f"no reply within {seconds:.0f}s") from None
    if error is not None:
        raise error
    return value


def _timed_stream(open_stream, first_token_timeout: float, on_wait=None):
    """Yield text from ``open_stream(handles)`` with a real time limit.

    HTTP timeouts are not enough: OpenRouter sends keep-alive lines while a
    request queues, and thinking models stay silent, so a call can hang for
    minutes. Reading in a thread lets the caller stop waiting.
    """
    items: queue.Queue = queue.Queue()
    stop = threading.Event()
    handles: list = []

    def pump() -> None:
        try:
            for text in open_stream(handles):
                if stop.is_set():
                    return
                items.put((text, None))
            items.put((None, None))
        except BaseException as exc:
            items.put((None, exc))

    threading.Thread(target=pump, daemon=True).start()
    started = last = time.monotonic()
    got_text = False
    try:
        while True:
            now = time.monotonic()
            deadline = last + STALL_TIMEOUT if got_text else started + first_token_timeout
            if now >= deadline:
                raise TimeoutError("the model stopped responding" if got_text else "no answer in time")
            try:
                text, error = items.get(timeout=min(1.0, deadline - now))
            except queue.Empty:
                if on_wait and not got_text:
                    on_wait(time.monotonic() - started)
                continue
            if error is not None:
                raise error
            if text is None:
                return
            got_text = True
            last = time.monotonic()
            yield text
    finally:
        stop.set()
        for handle in handles:
            try:
                handle.close()
            except Exception:
                pass


def _drop_think_block(chunks):
    """Hide a leading <think>...</think> block that some local models print."""
    head, done = "", False
    for text in chunks:
        if done:
            yield text
            continue
        head += text
        start = head.lstrip()
        if start.startswith("<think>"):
            if "</think>" not in start:
                continue
            start = start.split("</think>", 1)[1].lstrip()
        elif "<think>".startswith(start):
            continue
        done = True
        if start:
            yield start
    if not done and head.strip() and not head.lstrip().startswith("<think>"):
        yield head


FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|those|these|that one|this one|the (first|second|third|last) one|above|previous|earlier)\b",
    re.IGNORECASE,
)

SUMMARY_WORDS = ("summarize", "summary", "overview", "tldr")

METADATA_WORDS = ("page", "pages", "file", "files", "chunk", "chunks", "document", "documents")

# "What's the title of it?", but not "the name of the tenant in this document".
NAME_OF_IT = re.compile(r"\b(title|name)( name)? (of|for) (it|this|the|these|my)"
                        r"( (document|file|pdf|book|documents|files))?\W*$")
METADATA_CUES = ("how many", "count", "total", "indexed", "uploaded", "which file")

HOW_MANY_FILES_RE = re.compile(
    r"\bhow many (?:\w+ ){0,2}(?:pages?|files?|chunks?|documents?)\b"
)

ELLIPSIS_RE = re.compile(r"^\s*(and|but|so|then|also|why|what about|how about)\b", re.IGNORECASE)

# With chat history, only skip the rewrite for clearly self-contained questions.
MIN_TERMS_WITH_HISTORY = 5

def heuristic_intent(question: str) -> str:
    """Cheap intent detection with typo tolerance (used to skip an LLM call)."""
    q = question.lower()
    found = re.findall(r"[a-z]+", q)

    def has(word: str) -> bool:
        return word in found or bool(
            difflib.get_close_matches(word, found, n=1, cutoff=0.82)
        )

    if (
        any(has(word) for word in SUMMARY_WORDS)
        or asks_for_summary(question)
        or "what is this about" in q
        or "key topics" in q
        or "main topics" in q
    ):
        return "summary"
    if NAME_OF_IT.search(q) or (
            any(word in q for word in METADATA_WORDS) and any(cue in q for cue in METADATA_CUES)):
        # "How many leave days does the document allow?" is about the content.
        if "how many" in q and not HOW_MANY_FILES_RE.search(q):
            return "qa"
        return "metadata"
    return "qa"

def cheap_query_variants(question: str) -> list[str]:
    """Two searches without paying for an LLM rewrite."""
    variants = [question.strip()]
    keywords = " ".join(words(question))
    if keywords and keywords.lower() != question.strip().lower():
        variants.append(keywords)
    return variants

def other_language(question: str, scripts: tuple[str, ...]) -> bool:
    """Whether some documents are written in letters the question doesn't use.

    Matching words can't find those, so the search needs a translation.
    """
    return bool(set(scripts) - set(scripts_in([question])))


def refers_back(question: str) -> bool:
    """Whether a question is about something said before, like "and the second one?"."""
    return bool(FOLLOWUP_RE.search(question) or ELLIPSIS_RE.search(question))


def plan_query(
    question: str, history: list[dict], index: BM25Index
) -> dict | None:
    """Return a rewrite-free plan when the question is already self-contained."""
    if history and refers_back(question):
        return None

    intent = heuristic_intent(question)
    if intent != "qa":
        # Summary/metadata branches don't use the search query.
        return {"standalone_query": question, "intent": intent, "query_variants": [question]}

    if len(question.split()) < 5 or FOLLOWUP_RE.search(question):
        return None
    if other_language(question, index.scripts):
        return None
    if history and scripts_in([question]) != ("LATIN",):
        return None  # follow-ups are only recognised in English

    # Many unknown terms usually means a typo: let the LLM normalize them.
    terms = words(question)
    if history and len(set(terms)) < MIN_TERMS_WITH_HISTORY:
        return None
    unknown = sum(1 for term in terms if not index.knows(term))
    if terms and unknown / len(terms) > 0.3:
        return None

    return {
        "standalone_query": question,
        "intent": "qa",
        "query_variants": cheap_query_variants(question),
    }

def _parse_rewrite(text: str, question: str) -> dict:
    """Read the rewrite JSON, tolerating code fences and surrounding prose."""
    start, end = text.find("{"), text.rfind("}")
    result = json.loads(text[start : end + 1])
    standalone = str(result.get("standalone_query") or "").strip() or question
    intent = result.get("intent")
    variants = result.get("query_variants")
    variants = [v for v in variants if isinstance(v, str)] if isinstance(variants, list) else []
    return {
        "standalone_query": standalone,
        "intent": intent if intent in ("metadata", "summary", "qa") else "qa",
        "query_variants": variants[:3] or [standalone],
        "rewritten": True,
    }


def plain_query(question: str, history: list[dict]) -> dict:
    """Search plan used when the rewrite is unavailable or too slow."""
    previous = next(
        (m.get("content") or "" for m in reversed(history) if m.get("role") == "user"), ""
    )
    follows = refers_back(question)
    # Searching with the previous question too keeps follow-ups on topic.
    search = f"{previous} {question}".strip() if previous and follows else question
    return {
        "standalone_query": search,
        "intent": ("qa" if follows and not NAME_OF_IT.search(question.lower())
                   else heuristic_intent(question)),
        "query_variants": [question],
    }


def rewrite_question(
    question: str,
    history: list[dict],
    api_key: str | None,
    model: str,
    base_url: str = OPENROUTER_BASE_URL,
    *,
    deny_training: bool = True,
    provider: str = "",
    timeout: float = REWRITE_TIMEOUT,
    scripts: tuple[str, ...] = (),
    mask=None,
    on_send=lambda _messages: None,
    on_spent=lambda _model, _tokens: None,
) -> dict:
    """Use the LLM to rewrite the question into a standalone query, detect intent,
    and generate keyword variants. Falls back to a plain search on failure,
    missing key, or after ``timeout`` seconds."""
    if not api_key or not api_key.strip():
        return plain_query(question, history)

    context_lines = []
    for m in [m for m in history if not m.get("is_error")][-4:]:
        role = m["role"]
        content = redact_secrets((m.get("content") or "")[:REWRITE_HISTORY_CHARS])
        context_lines.append(f"{role.upper()}: {content}")
    conversation = "\n".join(context_lines)
    languages = ""
    if other_language(question, scripts):
        languages = (
            f"\n\nTHE DOCUMENTS ARE WRITTEN IN: {', '.join(script_name(s) for s in scripts)}. "
            "The question uses another language or script. Keep standalone_query in the language "
            "of the question, but write query_variants in the language and script of the "
            "documents: translate the important words, using the terms such documents would use."
        )

    messages = [
        {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
        {"role": "user", "content": (
            f"CONVERSATION HISTORY:\n{conversation}\n\n"
            f"NEW QUESTION: {redact_secrets(question)}{languages}"
        )},
    ]
    if mask is not None:
        messages = mask.hide_messages(messages)
    on_send(messages)

    def ask() -> str:
        kind = langchain_kind(provider)
        if kind:
            lc_messages = _to_langchain_messages(messages)
            chat = _build_langchain_chat(kind, api_key, model, max_tokens=REWRITE_MAX_TOKENS)
            try:
                resp = chat.invoke(lc_messages)
            except Exception as exc:
                if not _rejects_effort(exc):
                    raise
                chat = _build_langchain_chat(
                    kind, api_key, model, use_low_thinking=False, max_tokens=REWRITE_MAX_TOKENS
                )
                resp = chat.invoke(lc_messages)
            text = _lc_content_text(getattr(resp, "content", ""))
            on_spent(model, about_tokens(*(m["content"] for m in messages), text))
            return text
        options = request_options(
            base_url, model, deny_training=deny_training, max_tokens=REWRITE_MAX_TOKENS
        )
        resp = _create_completion(_openai_client(api_key, base_url), model, messages, options)
        text = resp.choices[0].message.content or ""
        on_spent(model, _reported_tokens(resp) or about_tokens(
            *(m["content"] for m in messages), text))
        return text

    try:
        reply = run_with_deadline(ask, timeout)
        if mask is not None:  # the search needs the real values
            reply = mask.show(reply)
        return _parse_rewrite(reply, question)
    except Exception:
        return plain_query(question, history)

def build_meta_header(chunks: list[Chunk]) -> str:
    """One-line file inventory so the LLM can answer document-level questions."""
    file_pages: dict[str, int] = {}
    for c in chunks:
        file_pages[c.filename] = max(file_pages.get(c.filename, 0), c.page)
    items = list(file_pages.items())
    files = ", ".join(f"{name} ({pages} pages)" for name, pages in items[:10])
    if len(items) > 10:
        files += f", and {len(items) - 10} more sources"
    return f"Indexed sources: {files}.\n\n"

def _clip_context(text: str) -> str:
    if len(text) <= MAX_CONTEXT_CHARS:
        return text
    return text[:MAX_CONTEXT_CHARS].rsplit(" ", 1)[0] + " …"

def build_messages(
    question: str,
    retrieved: list[tuple[Chunk, float]],
    all_chunks: list[Chunk],
    standalone: str = "",
    detailed: bool = False,
    how: str = "",
) -> list[dict]:
    meta = build_meta_header(all_chunks)
    context = "\n\n".join(
        f"[{chunk.filename}, Page {chunk.page}]\n"
        + (f"Section: {redact_secrets(chunk.section)}\n" if chunk.section else "")
        + _clip_context(redact_secrets(chunk.text))
        for chunk, _score in retrieved
    )
    asked = redact_secrets(question)
    if standalone and standalone.strip() != question.strip():
        # The model does not see the chat, so spell out what a follow-up means.
        asked += f"\n(From the conversation, this means: {redact_secrets(standalone)})"
    return [
        {"role": "system",
         "content": SYSTEM_PROMPT + (DETAILED_STYLE if detailed else SHORT_STYLE)
         + (f"\n\nHow to answer this one:\n{how}" if how else "")},
        {"role": "user", "content": f"{meta}CONTEXT:\n{context}\n\nQUESTION: {asked}"},
    ]

def _langchain_text(kind: str, api_key: str, model: str, messages: list[dict], max_tokens: int):
    lc_messages = _to_langchain_messages(messages)
    yielded_any = False
    for low_thinking in (True, False):
        chat = _build_langchain_chat(kind, api_key, model, low_thinking, max_tokens)
        try:
            for chunk in chat.stream(lc_messages):
                text = _lc_content_text(getattr(chunk, "content", ""))
                if text:
                    yielded_any = True
                    yield text
            return
        except Exception as exc:
            # Models that reject the low-thinking setting: retry once without
            # it (only safe before any output).
            if yielded_any or not low_thinking or not _rejects_effort(exc):
                raise


def about_tokens(*texts: str) -> int:
    """A rough count, for providers that don't say. Bytes, because a letter of
    Hindi or Odia takes about three times as many tokens as an English one."""
    return sum(len(text.encode()) for text in texts) // 4


def _reported_tokens(part) -> int:
    """The tokens a provider says it used. Groq puts them in a field of its own."""
    usage = getattr(part, "usage", None)
    if usage is None:
        own = getattr(part, "x_groq", None)
        usage = own.get("usage") if isinstance(own, dict) else getattr(own, "usage", None)
    total = usage.get("total_tokens") if isinstance(usage, dict) else getattr(
        usage, "total_tokens", None)
    return total if isinstance(total, int) else 0


def _openai_text(api_key, model, messages, base_url, options, handles: list, reported: list):
    stream = _create_completion(
        _openai_client(api_key, base_url), model, messages, options, stream=True
    )
    handles.append(stream)
    for part in stream:
        reported.append(_reported_tokens(part))
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def stream_answer(
    api_key: str,
    model: str,
    messages: list[dict],
    base_url: str = OPENROUTER_BASE_URL,
    *,
    deny_training: bool = True,
    provider: str = "",
    first_token_timeout: float = LAST_MODEL_TIMEOUT,
    max_tokens: int = MAX_ANSWER_TOKENS,
    on_wait=None,
    on_spent=None,
):
    """Stream one model's answer. Every failure is raised as an LLMError.

    ``on_spent(model, tokens)`` is called once when the model wrote something.
    """
    problem = check_base_url(provider, base_url)
    if problem:
        raise LLMError("setup", problem)
    safe_messages = [
        {
            **message,
            "content": redact_secrets(message["content"])
            if isinstance(message.get("content"), str)
            else message.get("content"),
        }
        for message in messages
    ]
    kind = langchain_kind(provider)

    def open_stream(handles: list):
        if kind:
            return _langchain_text(kind, api_key, model, safe_messages, max_tokens)
        options = request_options(
            base_url, model, deny_training=deny_training, max_tokens=max_tokens
        )
        return _openai_text(api_key, model, safe_messages, base_url, options, handles, reported)

    reported: list[int] = []
    written: list[str] = []
    has_text = False
    try:
        for text in _drop_think_block(_timed_stream(open_stream, first_token_timeout, on_wait)):
            has_text = has_text or bool(text.strip())
            written.append(text)
            yield text
    except Exception as exc:
        raise explain_error(exc, provider, model) from exc
    finally:  # also when the reader closed the page halfway
        if written and on_spent:
            on_spent(model, max(reported, default=0) or about_tokens(
                *(m["content"] for m in safe_messages if isinstance(m.get("content"), str)),
                *written))
    if not has_text:
        raise LLMError("empty", f"{model} returned an empty answer.")


def model_chain(provider: str, model: str) -> list[str]:
    """The chosen model, then same-provider alternatives.

    On OpenRouter the alternatives are free models, used only when the chosen
    one is free too, so a paid choice is never silently downgraded.
    """
    fallbacks = PROVIDERS.get(provider, {}).get("fallbacks", [])
    if provider == "OpenRouter" and not (model == DEFAULT_MODEL or model.endswith(":free")):
        fallbacks = []
    known = [PROVIDERS.get(provider, {}).get("model"), *fallbacks] if fallbacks else []
    return [model] + [name for name in known if name and name != model]


def generate_answer(
    api_key: str,
    model: str,
    messages: list[dict],
    base_url: str = OPENROUTER_BASE_URL,
    *,
    deny_training: bool = True,
    provider: str = "",
    allow_fallback: bool = True,
    on_wait=None,
    on_switch=None,
    on_spent=None,
):
    """Stream an answer, moving to the next model if one fails before any text."""
    chain = model_chain(provider, model) if allow_fallback else [model]
    first_error: LLMError | None = None
    for position, name in enumerate(chain):
        is_last = position == len(chain) - 1
        if is_local_url(base_url) and not langchain_kind(provider):
            limit = LOCAL_FIRST_TOKEN_TIMEOUT
        else:
            limit = LAST_MODEL_TIMEOUT if is_last else FIRST_TOKEN_TIMEOUT
        started = False
        try:
            for text in stream_answer(
                api_key, name, messages, base_url, deny_training=deny_training,
                provider=provider, first_token_timeout=limit, on_wait=on_wait, on_spent=on_spent,
            ):
                started = started or bool(text.strip())
                yield text
            return
        except LLMError as exc:
            first_error = first_error or exc
            if started or exc.kind not in RETRYABLE_KINDS:
                raise
            if is_last:
                raise first_error from exc
            if on_switch:
                on_switch(name, chain[position + 1], exc)


def list_models(provider: str, api_key: str, base_url: str = "") -> list[str]:
    """Model IDs this key can use, straight from the provider."""
    kind = langchain_kind(provider)
    if kind == "anthropic":
        import anthropic

        client = anthropic.Anthropic(api_key=api_key, timeout=10.0, max_retries=0)
        return [m.id for m in client.models.list()]
    if kind == "google":
        from google import genai

        return [
            (m.name or "").removeprefix("models/")
            for m in genai.Client(api_key=api_key).models.list()
            if "generateContent" in (getattr(m, "supported_actions", None) or [])
        ]
    return [m.id for m in _openai_client(api_key, base_url).models.list()]


def check_connection(
    provider: str, api_key: str, base_url: str, model: str, *, deny_training: bool = True
) -> dict:
    """Send one tiny prompt (no document text) and report how it went."""
    started = time.monotonic()
    report = {"ok": False, "seconds": 0.0, "kind": "", "message": "", "models": []}
    local = is_local_url(base_url) and not langchain_kind(provider)
    try:
        for _text in stream_answer(
            api_key, model, [{"role": "user", "content": "Reply with the word OK."}],
            base_url, deny_training=deny_training, provider=provider,
            first_token_timeout=LOCAL_FIRST_TOKEN_TIMEOUT if local else FIRST_TOKEN_TIMEOUT,
        ):
            break
        report["ok"] = True
        report["seconds"] = time.monotonic() - started
        report["message"] = f"{model} answered in {report['seconds']:.1f}s."
    except LLMError as exc:
        report["seconds"] = time.monotonic() - started
        report["kind"], report["message"] = exc.kind, str(exc)
        if exc.kind == "model":
            try:
                report["models"] = sorted(
                    run_with_deadline(lambda: list_models(provider, api_key, base_url), 10.0)
                )
            except Exception:
                pass
    return report


_WARMED: set[str] = set()


def warm_up(provider: str) -> None:
    """Load the provider's SDK in the background (0.5-1.6s) before it is needed."""
    module = {
        "anthropic": "langchain_anthropic", "google": "langchain_google_genai",
    }.get(langchain_kind(provider) or "", "openai")
    if module in _WARMED:
        return
    _WARMED.add(module)

    def load() -> None:
        try:
            __import__(module)
        except Exception:
            pass

    threading.Thread(target=load, daemon=True).start()


def embed_texts(
    api_key: str,
    model: str,
    texts: list[str],
    base_url: str = OPENROUTER_BASE_URL,
    batch_size: int = 64,
    *,
    deny_training: bool = True,
    provider: str = "",
) -> list[list[float]]:
    """Embed texts with any OpenAI-compatible /embeddings endpoint.

    LangChain providers: Google Gemini embeds via LangChain; Anthropic has
    no embeddings API, so it raises (callers fall back to BM25 only).
    """
    kind = langchain_kind(provider)
    if kind == "google":
        try:
            from langchain_google_genai import GoogleGenerativeAIEmbeddings
        except ImportError as exc:
            raise RuntimeError(LANGCHAIN_INSTALL_HINT) from exc
        embeddings_model = GoogleGenerativeAIEmbeddings(
            model=model, google_api_key=api_key
        )
        vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = [redact_secrets(t) for t in texts[start : start + batch_size]]
            vectors.extend(embeddings_model.embed_documents(batch))
        return vectors
    if kind:
        raise RuntimeError(
            f"{provider} has no embeddings API. Use an OpenAI-compatible or "
            "Google embedding model for hybrid retrieval, or continue with BM25 only."
        )

    problem = check_base_url(provider, base_url)
    if problem:
        raise LLMError("setup", problem)
    client = _openai_client(api_key, base_url)
    extra = privacy_extra_body(base_url, deny_training=deny_training)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = [redact_secrets(t) for t in texts[start : start + batch_size]]
        response = client.embeddings.create(
            model=model,
            input=batch,
            **({"extra_body": extra} if extra else {}),
        )
        vectors.extend(item.embedding for item in response.data)
    return vectors
