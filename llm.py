"""LLM providers, prompts, query planning and grounded message building."""

from __future__ import annotations

import difflib
import json
import os
import re
from urllib.parse import urlparse

from retrieval import BM25Index, Chunk, tokenize
from text_utils import FALLBACK_ANSWER


OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"

DEFAULT_MODEL = "openrouter/free"

PROVIDERS: dict[str, dict] = {
    "OpenRouter": {
        "base_url": "https://openrouter.ai/api/v1",
        "model": "openrouter/free",
        "env": "OPENROUTER_API_KEY",
        "local": False,
    },
    "OpenAI": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "env": "OPENAI_API_KEY",
        "local": False,
    },
    "Groq": {
        "base_url": "https://api.groq.com/openai/v1",
        "model": "llama-3.3-70b-versatile",
        "env": "GROQ_API_KEY",
        "local": False,
    },
    "Together AI": {
        "base_url": "https://api.together.xyz/v1",
        "model": "meta-llama/Llama-3.3-70B-Instruct-Turbo",
        "env": "TOGETHER_API_KEY",
        "local": False,
    },
    "DeepSeek": {
        "base_url": "https://api.deepseek.com/v1",
        "model": "deepseek-chat",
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
        "model": "grok-3",
        "env": "XAI_API_KEY",
        "local": False,
    },
    "Fireworks AI": {
        "base_url": "https://api.fireworks.ai/inference/v1",
        "model": "accounts/fireworks/models/llama-v3p3-70b-instruct",
        "env": "FIREWORKS_API_KEY",
        "local": False,
    },
    "Cerebras": {
        "base_url": "https://api.cerebras.ai/v1",
        "model": "llama-3.3-70b",
        "env": "CEREBRAS_API_KEY",
        "local": False,
    },
    # Non-OpenAI-compatible providers connect through LangChain instead of
    # the openai SDK. They need the optional extras (see
    # requirements-langchain.txt); the default providers above do not.
    "Anthropic (Claude)": {
        "base_url": "",
        "model": "claude-sonnet-4-5",
        "env": "ANTHROPIC_API_KEY",
        "local": False,
        "langchain": "anthropic",
    },
    "Google Gemini": {
        "base_url": "",
        "model": "gemini-3.8-flash",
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

MAX_ANSWER_TOKENS = 900

REWRITE_HISTORY_CHARS = 400

SYSTEM_PROMPT = f"""You are a document question-answering assistant. Answer strictly from the CONTEXT supplied by the user.

Rules:
1. Use ONLY the CONTEXT. Do not use outside knowledge and do not guess.
2. After every claim, add an inline citation in the exact format [Filename, Page X], taking the filename and page number from the context headers.
3. If the CONTEXT does not contain the answer, reply only with: {FALLBACK_ANSWER}
4. If sources disagree, say so and cite both.

Answer style (clean and scannable):
- Start directly with the answer in the first sentence. Never restate the question or add filler.
- Use clean bullet points with **bold lead-ins** for key concepts, steps, or comparisons.
- Use short, natural paragraphs (2-3 sentences max) and Markdown tables when comparing multiple items.
- Use at most 2-3 clear ### headings for longer multi-part answers.
- Write clearly in your own words; use brief quotes only when exact phrasing matters."""

REWRITE_SYSTEM_PROMPT = """You are a query intelligence assistant. Given a conversation history and a new user question, produce a JSON object with:
1. "standalone_query": a typo-corrected, self-contained search query that resolves pronouns and follow-ups (e.g., "explain the second one" -> "explain Experienced Artist in the music analogy").
2. "intent": one of "metadata", "summary", or "qa".
   - "metadata": questions about document inventory, page counts, file names, total chunks.
   - "summary": requests to summarize, overview, or key topics of the documents.
   - "qa": standard analytical questions about document content.
3. "query_variants": 2-3 concise keyword/synonym variations of standalone_query to improve keyword recall.

Respond ONLY with valid JSON, no markdown fences, no extra text."""

MISSING_KEY_ERROR = "Missing API key. Add it in the sidebar or set the provider's API key environment variable."

# --- Privacy safeguards for text sent to third-party models -----------------
# Stored documents are never altered; redaction applies only to the copy
# transmitted to an LLM/embedding provider.

_PRIVATE_KEY_RE = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)
_SECRET_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\bsk-(?:or-v1-)?[A-Za-z0-9_-]{8,}"), "[REDACTED_API_KEY]"),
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


def privacy_extra_body(base_url: str, *, deny_training: bool = True) -> dict:
    """OpenRouter provider routing that refuses providers which train on prompts.

    Returns {} for non-OpenRouter endpoints (their APIs have different
    terms and may reject unknown fields) or when the user opts out, so
    callers can pass the result as extra_body only when non-empty.
    """
    if not deny_training:
        return {}
    host = (urlparse(base_url or "").hostname or "").lower()
    if host != "openrouter.ai" and not host.endswith(".openrouter.ai"):
        return {}
    return {"provider": {"data_collection": "deny"}}


def get_api_key(sidebar_value: str | None, env_name: str = "OPENROUTER_API_KEY") -> str | None:
    key = (sidebar_value or "").strip() or os.environ.get(env_name, "").strip()
    return key or None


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


def _build_langchain_chat(kind: str, api_key: str, model: str, use_low_thinking: bool = True):
    # Bounded calls: default SDK retries (6x) with backoff on throttling
    # can silently eat many minutes before the first visible token, so
    # cap timeout/retries. Gemini 3.x thinks before emitting visible
    # tokens (TTFT was ~386s at the default level, while MINIMAL is
    # rejected with INVALID_ARGUMENT), so ask for LOW thinking and let
    # callers fall back to no thinking level if the model rejects it.
    try:
        if kind == "anthropic":
            from langchain_anthropic import ChatAnthropic

            return ChatAnthropic(
                model=model, api_key=api_key, temperature=0.0,
                max_tokens=MAX_ANSWER_TOKENS, timeout=90.0, max_retries=1,
            )
        if kind == "google":
            from langchain_google_genai import ChatGoogleGenerativeAI

            kwargs = dict(
                model=model, google_api_key=api_key, temperature=0.0,
                max_output_tokens=MAX_ANSWER_TOKENS, timeout=180.0, max_retries=1,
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

FOLLOWUP_RE = re.compile(
    r"\b(it|its|they|them|those|these|that one|this one|the (first|second|third|last) one|above|previous|earlier)\b",
    re.IGNORECASE,
)

SUMMARY_WORDS = ("summarize", "summary", "overview", "tldr")

METADATA_WORDS = ("page", "pages", "file", "files", "chunk", "chunks", "document", "documents")

METADATA_CUES = ("how many", "count", "total", "indexed", "uploaded", "which file")

def heuristic_intent(question: str) -> str:
    """Cheap intent detection with typo tolerance (used to skip an LLM call)."""
    q = question.lower()
    words = re.findall(r"[a-z]+", q)

    def has(word: str) -> bool:
        return word in words or bool(
            difflib.get_close_matches(word, words, n=1, cutoff=0.82)
        )

    if (
        any(has(word) for word in SUMMARY_WORDS)
        or "what is this about" in q
        or "key topics" in q
        or "main topics" in q
    ):
        return "summary"
    if any(word in q for word in METADATA_WORDS) and any(cue in q for cue in METADATA_CUES):
        return "metadata"
    return "qa"

def cheap_query_variants(question: str) -> list[str]:
    """Two BM25 queries for RRF without paying for an LLM rewrite."""
    variants = [question.strip()]
    keywords = " ".join(tokenize(question))
    if keywords and keywords.lower() != question.strip().lower():
        variants.append(keywords)
    return variants

def plan_query(
    question: str, history: list[dict], index: BM25Index
) -> dict | None:
    """Return a rewrite-free plan when the question is already self-contained."""
    if history:
        return None

    intent = heuristic_intent(question)
    if intent != "qa":
        # Summary/metadata branches don't use the search query.
        return {"standalone_query": question, "intent": intent, "query_variants": [question]}

    if len(question.split()) < 5 or FOLLOWUP_RE.search(question):
        return None

    # Many unknown terms usually means a typo: let the LLM normalize them.
    terms = tokenize(question)
    unknown = sum(1 for term in terms if term not in index.idf)
    if terms and unknown / len(terms) > 0.3:
        return None

    return {
        "standalone_query": question,
        "intent": "qa",
        "query_variants": cheap_query_variants(question),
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
) -> dict:
    """Use the LLM to rewrite the question into a standalone query, detect intent,
    and generate keyword variants. Falls back to raw QA on failure or missing key."""
    if not api_key or not api_key.strip():
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }

    context_lines = []
    for m in history[-4:]:
        role = m["role"]
        content = redact_secrets((m.get("content") or "")[:REWRITE_HISTORY_CHARS])
        context_lines.append(f"{role.upper()}: {content}")
    conversation = "\n".join(context_lines)

    user = f"CONVERSATION HISTORY:\n{conversation}\n\nNEW QUESTION: {redact_secrets(question)}"

    try:
        kind = langchain_kind(provider)
        if kind:
            lc_messages = _to_langchain_messages([
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ])
            chat = _build_langchain_chat(kind, api_key, model)
            try:
                resp = chat.invoke(lc_messages)
            except Exception as exc:
                if kind == "google" and "Thinking level" in str(exc):
                    chat = _build_langchain_chat(
                        kind, api_key, model, use_low_thinking=False
                    )
                    resp = chat.invoke(lc_messages)
                else:
                    raise
            text = _lc_content_text(getattr(resp, "content", "")) or "{}"
        else:
            from openai import OpenAI

            client = OpenAI(base_url=base_url, api_key=api_key, timeout=90.0, max_retries=1)
            extra = privacy_extra_body(base_url, deny_training=deny_training)
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ],
                temperature=0.0,
                **({"extra_body": extra} if extra else {}),
            )
            text = resp.choices[0].message.content or "{}"
        result = json.loads(text)
        return {
            "standalone_query": result.get("standalone_query", question),
            "intent": result.get("intent", "qa"),
            "query_variants": result.get("query_variants", [question]),
        }
    except Exception:
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }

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

def build_messages(question: str, retrieved: list[tuple[Chunk, float]], all_chunks: list[Chunk]) -> list[dict]:
    meta = build_meta_header(all_chunks)
    context = "\n\n".join(
        f"[{chunk.filename}, Page {chunk.page}]\n{_clip_context(redact_secrets(chunk.text))}"
        for chunk, _score in retrieved
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{meta}CONTEXT:\n{context}\n\nQUESTION: {redact_secrets(question)}"},
    ]

def stream_answer(
    api_key: str,
    model: str,
    messages: list[dict],
    base_url: str = OPENROUTER_BASE_URL,
    *,
    deny_training: bool = True,
    provider: str = "",
):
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
    if kind:
        lc_messages = _to_langchain_messages(safe_messages)
        chat = _build_langchain_chat(kind, api_key, model)
        yielded_any = False
        try:
            for chunk in chat.stream(lc_messages):
                text = _lc_content_text(getattr(chunk, "content", ""))
                if text:
                    yielded_any = True
                    yield text
        except Exception as exc:
            # Gemini models that reject thinking level LOW: retry once
            # with no thinking level set (only safe before any output).
            if kind == "google" and not yielded_any and "Thinking level" in str(exc):
                chat = _build_langchain_chat(
                    kind, api_key, model, use_low_thinking=False
                )
                for chunk in chat.stream(lc_messages):
                    text = _lc_content_text(getattr(chunk, "content", ""))
                    if text:
                        yield text
            else:
                raise
        return

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=90.0, max_retries=1)
    extra = privacy_extra_body(base_url, deny_training=deny_training)
    yielded = False
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=safe_messages,
            temperature=0.0,
            max_tokens=MAX_ANSWER_TOKENS,
            stream=True,
            **({"extra_body": extra} if extra else {}),
        )
        for part in stream:
            if part.choices and part.choices[0].delta.content:
                yielded = True
                yield part.choices[0].delta.content
    except Exception as exc:
        if extra and not yielded:
            raise RuntimeError(
                "No OpenRouter provider is available for this model without "
                "training on prompts (Block training is on). Unticked "
                "'Block training (OpenRouter)' in the sidebar, or choose "
                "another model."
            ) from exc
        raise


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

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=90.0, max_retries=1)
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
