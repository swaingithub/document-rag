"""LLM providers, prompts, query planning and grounded message building."""

from __future__ import annotations

import difflib
import json
import os
import re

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

MAX_ANSWER_TOKENS = 1500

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

def get_api_key(sidebar_value: str | None, env_name: str = "OPENROUTER_API_KEY") -> str | None:
    key = (sidebar_value or "").strip() or os.environ.get(env_name, "").strip()
    return key or None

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
) -> dict:
    """Use the LLM to rewrite the question into a standalone query, detect intent,
    and generate keyword variants. Falls back to raw QA on failure or missing key."""
    if not api_key or not api_key.strip():
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }

    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)

    context_lines = []
    for m in history[-4:]:
        role = m["role"]
        content = (m.get("content") or "")[:REWRITE_HISTORY_CHARS]
        context_lines.append(f"{role.upper()}: {content}")
    conversation = "\n".join(context_lines)

    user = f"CONVERSATION HISTORY:\n{conversation}\n\nNEW QUESTION: {question}"

    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": REWRITE_SYSTEM_PROMPT},
                {"role": "user", "content": user},
            ],
            temperature=0.0,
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
        f"[{chunk.filename}, Page {chunk.page}]\n{_clip_context(chunk.text)}"
        for chunk, _score in retrieved
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{meta}CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]

def stream_answer(
    api_key: str,
    model: str,
    messages: list[dict],
    base_url: str = OPENROUTER_BASE_URL,
):
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        max_tokens=MAX_ANSWER_TOKENS,
        stream=True,
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def embed_texts(
    api_key: str,
    model: str,
    texts: list[str],
    base_url: str = OPENROUTER_BASE_URL,
    batch_size: int = 64,
) -> list[list[float]]:
    """Embed texts with any OpenAI-compatible /embeddings endpoint."""
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key)
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        response = client.embeddings.create(model=model, input=batch)
        vectors.extend(item.embedding for item in response.data)
    return vectors
