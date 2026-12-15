"""Lightweight Document Q&A (RAG) app — editorial dark theme, live streaming, zero model downloads.

Stack:
- Streamlit           UI
- NumPy BM25          local retrieval (no GPU, no torch, no model downloads)
- OpenRouter          free LLM for grounded answer generation + query rewriting

Run:  streamlit run app.py
"""

from __future__ import annotations

import io
import json
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from datetime import datetime

import numpy as np
import streamlit as st
from docx import Document
from pypdf import PdfReader

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openrouter/free"
CHUNK_WORDS = 350
CHUNK_OVERLAP_WORDS = 60
TOP_K = 4
BM25_TOP_K = 8
RRF_K = 60
FUSED_TOP_K = 6
BM25_K1 = 1.5
BM25_B = 0.75

FALLBACK_ANSWER = "I could not find the answer to that in the uploaded documents."
MISSING_KEY_ERROR = "Missing OpenRouter API key. Add it in the sidebar or set OPENROUTER_API_KEY."

SYSTEM_PROMPT = """You are a document question-answering assistant. Answer strictly from the CONTEXT supplied by the user.

Rules:
1. Use ONLY the CONTEXT. Do not use outside knowledge and do not guess.
2. Give clear, thorough, well-structured explanations, comparisons, and step-by-step breakdowns.
3. After every claim, add an inline citation in the exact format [Filename, Page X], taking the filename and page number from the context headers.
4. If the CONTEXT does not contain the answer, reply only with: I could not find the answer to that in the uploaded documents.
5. If sources disagree, say so and cite both.
6. Be concise but complete; short quotes are fine, write mostly in your own words."""

REWRITE_SYSTEM_PROMPT = """You are a query intelligence assistant. Given a conversation history and a new user question, produce a JSON object with:
1. "standalone_query": a typo-corrected, self-contained search query that resolves pronouns and follow-ups (e.g., "explain the second one" -> "explain Experienced Artist in the music analogy").
2. "intent": one of "metadata", "summary", or "qa".
   - "metadata": questions about document inventory, page counts, file names, total chunks.
   - "summary": requests to summarize, overview, or key topics of the documents.
   - "qa": standard analytical questions about document content.
3. "query_variants": 2-3 concise keyword/synonym variations of standalone_query to improve keyword recall.

Respond ONLY with valid JSON, no markdown fences, no extra text."""

# ---------------------------------------------------------------------------
# CSS — sharp editorial dark theme, hairline borders, fade animations
# ---------------------------------------------------------------------------
ANIMATION_CSS = """
<style>
/* Global sharp edges */
.stApp { background: #0E1117; }
.stButton > button {
  border-radius: 0px !important;
  border: 1px solid #2A2D35 !important;
  transition: all 0.18s ease !important;
  background: #161A1E !important;
  color: #E6E9ED !important;
}
.stButton > button:hover {
  border-color: #3b4cca !important;
  background: #1A2028 !important;
  color: #FFFFFF !important;
}
.stTextInput > div > div > input {
  border-radius: 0px !important;
  border: 1px solid #2A2D35 !important;
  background: #161A1E !important;
  color: #E6E9ED !important;
}
.stAlert, .stSuccess, .stWarning, .stError {
  border-radius: 0px !important;
  border: 1px solid #2A2D35 !important;
}

/* Entrance animation */
@keyframes fadeSlideUp {
  from { opacity: 0; transform: translateY(8px); }
  to   { opacity: 1; transform: translateY(0); }
}
.msg-animate {
  animation: fadeSlideUp 0.28s ease-out forwards;
}
.source-card {
  animation: fadeSlideUp 0.28s ease-out forwards;
}

/* Citation badges */
.cite-pill {
  display: inline-block;
  background: #161A1E;
  border: 1px solid #2A2D35;
  color: #8ab4f8;
  padding: 1px 6px;
  border-radius: 0px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.76rem;
  margin: 0 2px;
  vertical-align: baseline;
  white-space: nowrap;
}

/* Page badge */
.page-badge {
  display: inline-block;
  background: #0E1117;
  border: 1px solid #2A2D35;
  color: #8ab4f8;
  padding: 1px 6px;
  border-radius: 0px;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.72rem;
  margin-left: 6px;
  white-space: nowrap;
}

/* Source card */
.source-card {
  border: 1px solid #2A2D35;
  border-radius: 0px;
  padding: 12px 16px;
  margin-bottom: 8px;
  background: #161A1E;
  transition: all 0.18s ease;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.source-card:hover {
  border-color: #3b4cca;
  background: #1A2028;
}

/* KPI strip */
.kpi-strip {
  display: flex;
  gap: 12px;
  margin: 8px 0 1.5rem 0;
}
.kpi-card {
  flex: 1;
  border: 1px solid #2A2D35;
  border-radius: 0px;
  padding: 14px 16px;
  background: #161A1E;
  display: flex;
  flex-direction: column;
  gap: 4px;
}
.kpi-label {
  font-size: 0.72rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: #8a8f98;
}
.kpi-value {
  font-size: 1.25rem;
  font-weight: 700;
  color: #E6E9ED;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
}

/* Status text inside pipeline */
.pipeline-note {
  font-size: 0.82rem;
  color: #8a8f98;
  margin: 2px 0;
}

/* App chrome */
[data-testid="stDeployButton"], [data-testid="stAppDeployButton"], .stAppDeployButton, #MainMenu, footer {
  display: none !important;
}

/* Constrain main content width for readability */
.main .block-container {
  max-width: 920px;
  margin: 0 auto;
  padding-top: 2rem;
}

/* Chat message accents */
.stChatMessage[data-testid="stChatMessage"] {
  border-radius: 0px;
}

/* Assistant bubble: subtle left-border accent */
.stChatMessage[data-testid="stChatMessage"].assistant,
div[data-testid="stChatMessage"]:has(div[data-testid="stChatMessageContent"][data-message-role="assistant"]) {
  border-left: 2px solid #2A2D35;
  padding-left: 10px;
}

/* Subtle timestamp styling */
.ts-caption {
  font-size: 0.72rem;
  color: #6B7280;
  margin-top: 4px;
}

/* Reduce gap between message and sources expander */
.stExpander {
  margin-top: 4px;
}

/* Remove colorful emoji avatars: keep minimal text avatars */
.stChatMessage .stAvatar, [data-testid="stChatMessageAvatar"] {
  display: none !important;
}

/* Tighten sidebar */
section[data-testid="stSidebar"] .stButton {
  margin-bottom: 4px;
}
section[data-testid="stSidebar"] .stTextInput {
  margin-bottom: 8px;
}
section[data-testid="stSidebar"] div[data-testid="stMetric"] {
  display: none;
}
</style>
"""

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Chunk:
    text: str
    filename: str
    page: int
    chunk_id: int = 0


@dataclass
class BM25Index:
    chunks: list[Chunk]
    doc_tokens: list[list[str]]
    doc_freqs: list[dict[str, int]]
    idf: dict[str, float]
    avg_len: float
    k1: float = BM25_K1
    b: float = BM25_B

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = BM25_K1, b: float = BM25_B) -> "BM25Index":
        doc_tokens = [tokenize(chunk.text) for chunk in chunks]
        doc_freqs = [term_frequencies(tokens) for tokens in doc_tokens]

        n_docs = len(doc_tokens)
        doc_frequency: dict[str, int] = {}
        for freqs in doc_freqs:
            for term in freqs:
                doc_frequency[term] = doc_frequency.get(term, 0) + 1
        idf = {
            term: float(np.log(1 + (n_docs - df + 0.5) / (df + 0.5)))
            for term, df in doc_frequency.items()
        }
        avg_len = (
            float(np.mean([len(tokens) for tokens in doc_tokens])) if doc_tokens else 0.0
        )
        return cls(chunks, doc_tokens, doc_freqs, idf, avg_len, k1, b)

    def scores(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)
        result = np.zeros(len(self.chunks), dtype=np.float32)
        if not query_terms or not self.chunks or self.avg_len == 0:
            return result

        for i, freqs in enumerate(self.doc_freqs):
            length = len(self.doc_tokens[i])
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += idf * (tf * (self.k1 + 1)) / denominator
            result[i] = score
        return result

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        ranked = np.argsort(-scores)[:top_k]
        return [
            (self.chunks[i], float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]


# ---------------------------------------------------------------------------
# Tokenization (BM25)
# ---------------------------------------------------------------------------
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    """a an and are as at be but by do does for from had has have he her his how i if
    in into is it its of on or she so than that the their them then there these they
    this to was we were what when where which who why will with you your""".split()
)

CITATION_RE = re.compile(r"\[([^\[\]]+),\s*Page\s*(\d+)\]")


def tokenize(text: str) -> list[str]:
    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS
    ]


def term_frequencies(tokens: list[str]) -> dict[str, int]:
    freqs: dict[str, int] = {}
    for token in tokens:
        freqs[token] = freqs.get(token, 0) + 1
    return freqs


def format_citations(text: str) -> str:
    """Wrap [Filename, Page X] citations in styled monospace badges."""
    text = CITATION_RE.sub(
        r'<span class="cite-pill">[\1, Page \2]</span>', text
    )
    # Remove stray space before punctuation: "[file.pdf, Page 9] ." -> "[file.pdf, Page 9]."
    text = re.sub(r'\](\s+)([,.\!?;:])', r']\2', text)
    return text


# ---------------------------------------------------------------------------
# Document extraction and chunking
# ---------------------------------------------------------------------------
def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs for a PDF, DOCX or TXT file."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        return [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]

    if suffix == ".docx":
        document = Document(io.BytesIO(data))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    parts.append(" | ".join(cells))
        return [(1, "\n".join(parts))]

    if suffix == ".txt":
        return [(1, data.decode("utf-8", errors="replace"))]

    raise ValueError(f"Unsupported file type: {suffix}")


def chunk_words(words: list[str], size: int, overlap: int) -> list[list[str]]:
    step = max(1, size - overlap)
    return [words[start : start + size] for start in range(0, len(words), step) if words[start : start + size]]


def chunk_pages(pages: list[tuple[int, str]], filename: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_number, text in pages:
        words = text.split()
        if not words:
            continue
        for idx, piece in enumerate(chunk_words(words, CHUNK_WORDS, CHUNK_OVERLAP_WORDS)):
            body = " ".join(piece).strip()
            if body:
                chunks.append(
                    Chunk(text=body, filename=filename, page=page_number, chunk_id=idx)
                )
    return chunks


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
@dataclass
class AppState:
    chunks: list[Chunk] = field(default_factory=list)
    index: BM25Index | None = None
    messages: list[dict] = field(default_factory=list)


def get_state() -> AppState:
    if "rag_state" not in st.session_state:
        st.session_state.rag_state = AppState()
    return st.session_state.rag_state


def add_documents(files) -> tuple[int, list[str]]:
    state = get_state()
    known = {(c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []

    for file in files:
        try:
            pages = extract_pages(file.name, file.getvalue())
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
            continue
        for chunk in chunk_pages(pages, file.name):
            key = (chunk.filename, chunk.page, chunk.text)
            if key not in known:
                state.chunks.append(chunk)
                known.add(key)
                added += 1

    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


def reset_documents() -> None:
    state = get_state()
    state.chunks = []
    state.index = None
    state.messages = []


# ---------------------------------------------------------------------------
# LLM (OpenRouter, OpenAI-compatible)
# ---------------------------------------------------------------------------
def get_api_key(sidebar_value: str | None) -> str | None:
    key = (sidebar_value or "").strip() or os.environ.get("OPENROUTER_API_KEY", "").strip()
    return key or None


def stream_answer(api_key: str, model: str, messages: list[dict]):
    from openai import OpenAI

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)
    stream = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0.0,
        stream=True,
    )
    for part in stream:
        if part.choices and part.choices[0].delta.content:
            yield part.choices[0].delta.content


def rewrite_question(question: str, history: list[dict], api_key: str | None, model: str) -> dict:
    """Use the LLM to rewrite the question into a standalone query, detect intent,
    and generate keyword variants. Falls back to raw QA on failure or missing key."""
    if not api_key or not api_key.strip():
        return {
            "standalone_query": question,
            "intent": "qa",
            "query_variants": [question],
        }

    from openai import OpenAI

    client = OpenAI(base_url=OPENROUTER_BASE_URL, api_key=api_key)

    context_lines = []
    for m in history[-4:]:
        role = m["role"]
        content = m.get("content", "")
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
    files = ", ".join(f"{name} ({pages} pages)" for name, pages in file_pages.items())
    return f"Uploaded files: {files}.\n\n"


def build_messages(question: str, retrieved: list[tuple[Chunk, float]], all_chunks: list[Chunk]) -> list[dict]:
    meta = build_meta_header(all_chunks)
    context = "\n\n".join(
        f"[{chunk.filename}, Page {chunk.page}]\n{chunk.text}"
        for chunk, _score in retrieved
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"{meta}CONTEXT:\n{context}\n\nQUESTION: {question}"},
    ]


def select_summary_chunks(all_chunks: list[Chunk]) -> list[Chunk]:
    """First 3 chunks of each file + up to 4 evenly spaced from the remainder."""
    file_chunks: dict[str, list[Chunk]] = {}
    for c in all_chunks:
        file_chunks.setdefault(c.filename, []).append(c)

    summary_chunks: list[Chunk] = []
    remaining: list[Chunk] = []
    for filename, chunks in file_chunks.items():
        summary_chunks.extend(chunks[:3])
        remaining.extend(chunks[3:])

    if remaining and len(remaining) > 4:
        indices = np.linspace(0, len(remaining) - 1, 4).astype(int)
        evenly_spaced = [remaining[i] for i in sorted(set(int(i) for i in indices.tolist()))]
    else:
        evenly_spaced = remaining[:4]

    all_selected = summary_chunks + evenly_spaced
    seen = set()
    deduped: list[Chunk] = []
    for c in all_selected:
        key = (c.filename, c.page, c.chunk_id)
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    deduped.sort(key=lambda c: (c.filename, c.page, c.chunk_id))
    return deduped


def rrf_fusion(
    index: BM25Index,
    standalone_query: str,
    query_variants: list[str],
    top_k_per_query: int = BM25_TOP_K,
    rrf_k: int = RRF_K,
    fused_top_k: int = FUSED_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Run BM25 on the standalone query and each variant, fuse with Reciprocal Rank Fusion."""
    queries = [standalone_query] + [v for v in query_variants if v and v != standalone_query]
    chunk_scores: dict[tuple[str, int, int], tuple[Chunk, float]] = {}

    for q in queries:
        results = index.search(q, top_k=top_k_per_query)
        for rank, (chunk, _score) in enumerate(results, start=1):
            key = (chunk.filename, chunk.page, chunk.chunk_id)
            rrf = 1.0 / (rrf_k + rank)
            if key not in chunk_scores:
                chunk_scores[key] = (chunk, rrf)
            else:
                _, existing = chunk_scores[key]
                chunk_scores[key] = (chunk, existing + rrf)

    fused = sorted(chunk_scores.values(), key=lambda x: x[1], reverse=True)
    return fused[:fused_top_k]


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
def render_kpi_strip(state) -> None:
    if not state.chunks:
        return
    unique_files = len({c.filename for c in state.chunks})
    cols = st.columns(3)
    kpis = [
        ("Files Indexed", str(unique_files)),
        ("Total Chunks", str(len(state.chunks))),
        ("Retrieval Engine", "BM25 · NumPy"),
    ]
    for col, (label, value) in zip(cols, kpis):
        with col:
            st.markdown(
                f"""
                <div class="kpi-card">
                  <div class="kpi-label">{label}</div>
                  <div class="kpi-value">{value}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_source_card(chunk: Chunk, score: float) -> None:
    st.markdown('<div class="source-card">', unsafe_allow_html=True)
    st.markdown(
        f"**{chunk.filename}** <span class='page-badge'>Page {chunk.page}</span>",
        unsafe_allow_html=True,
    )
    st.caption(f"chunk #{chunk.chunk_id}  ·  score {score:.3f}")
    st.text(chunk.text)
    st.markdown("</div>", unsafe_allow_html=True)


def render_sources_grid(retrieved: list[tuple[Chunk, float]], expanded: bool = False) -> None:
    with st.expander(f"Sources ({len(retrieved)})", expanded=expanded):
        cols = st.columns(2)
        for i, (chunk, score) in enumerate(retrieved):
            with cols[i % 2]:
                render_source_card(chunk, score)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon=":material/description:", layout="wide")
    st.markdown(ANIMATION_CSS, unsafe_allow_html=True)
    state = get_state()

    # ---- Header ----
    st.title("Lightweight Document Q&A")
    st.markdown(
        '<span style="background:#161A1E; border:1px solid #2A2D35; color:#8ab4f8; '
        'padding:2px 8px; font-size:0.72rem; font-family:monospace; margin-right:8px;">'
        'ZERO MODEL DOWNLOADS</span>'
        '<span style="background:#161A1E; border:1px solid #2A2D35; color:#8ab4f8; '
        'padding:2px 8px; font-size:0.72rem; font-family:monospace;">BM25 + OPENROUTER</span>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Local BM25 retrieval (NumPy) + a free OpenRouter LLM. "
        "No GPU, no local models, no PyTorch."
    )

    # ---- KPI strip ----
    render_kpi_strip(state)

    with st.sidebar:
        st.header("Documents")
        files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt"],
            accept_multiple_files=True,
            help="Text-based PDFs only - scanned PDFs need OCR first.",
        )
        if st.button("Index documents", type="primary", disabled=not files):
            added, errors = add_documents(files)
            for error in errors:
                st.error(error)
            if added:
                st.success(f"Indexed {added} new chunks.")

        st.divider()
        if st.button("Clear documents", disabled=not state.chunks):
            reset_documents()
            st.rerun()

        st.divider()
        st.subheader("Model")
        api_key_input = st.text_input(
            "OpenRouter API key",
            type="password",
            help="Optional if OPENROUTER_API_KEY is set in the environment.",
        )
        model = st.text_input("Model", value=DEFAULT_MODEL)
        st.caption("Free router model by default. Get a key at openrouter.ai/keys")

    if not state.chunks:
        st.info("Upload and index documents in the sidebar, then ask a question below.")
        return

    assert state.index is not None

    # ---- Render chat history strictly once ----
    for message in state.messages:
        role = message["role"]
        content = message["content"]
        if role == "assistant":
            content = format_citations(content)
        with st.chat_message(role):
            st.markdown(content, unsafe_allow_html=True)
            if message.get("sources"):
                render_sources_grid(
                    message["sources"],
                    expanded=message.get("sources_expanded", False),
                )
            if message.get("ts"):
                st.markdown(
                    f'<span class="ts-caption">{message["ts"]}</span>',
                    unsafe_allow_html=True,
                )

    # ---- New query ----
    question = st.chat_input("Ask a question about your documents...")
    if not question:
        return

    # Append user message and render it once
    state.messages.append(
        {"role": "user", "content": question, "ts": datetime.now().strftime("%H:%M")}
    )
    with st.chat_message("user"):
        st.markdown(question)
        st.markdown(
            f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
            unsafe_allow_html=True,
        )

    api_key = get_api_key(api_key_input)

    # ---- Query intelligence: rewrite + intent ----
    rewrite = rewrite_question(question, state.messages[:-1], api_key, model)
    standalone_query = rewrite["standalone_query"]
    intent = rewrite["intent"]
    query_variants = rewrite["query_variants"]

    # ---- Retrieve / route by intent ----
    t0 = time.time()

    if intent == "metadata":
        # Factual document inventory — no BM25 needed
        file_info: dict[str, dict] = {}
        for c in state.chunks:
            if c.filename not in file_info:
                file_info[c.filename] = {"max_page": c.page, "chunks": 0}
            file_info[c.filename]["max_page"] = max(file_info[c.filename]["max_page"], c.page)
            file_info[c.filename]["chunks"] += 1
        inventory_lines = [
            f"- {name}: {info['chunks']} chunks, up to Page {info['max_page']}"
            for name, info in file_info.items()
        ]
        # Build file-level source cards for the UI Sources panel
        results_ui = [
            (Chunk(text=f"{info['chunks']} chunks · up to Page {info['max_page']}", filename=name, page=info["max_page"], chunk_id=0), 1.0)
            for name, info in sorted(file_info.items())
        ]
        latency_ms = (time.time() - t0) * 1000
        context_text = "Uploaded files inventory:\n" + "\n".join(inventory_lines) + "\n\n"
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"{context_text}QUESTION: Answer about the uploaded document inventory using only the facts above. Cite [Filename, Page 1] when referencing specific files."},
        ]
        error = None
        answer = ""

        if not api_key or not api_key.strip():
            error = MISSING_KEY_ERROR
        else:
            try:
                answer_placeholder = st.empty()
                full_answer = ""
                with st.status("Running RAG pipeline", expanded=True) as pipeline:
                    pipeline.write(
                        f'<div class="pipeline-note">Intent: {intent} (metadata inventory)</div>',
                        unsafe_allow_html=True,
                    )
                    pipeline.write(
                        '<div class="pipeline-note">Streaming grounded answer from OpenRouter ...</div>',
                        unsafe_allow_html=True,
                    )
                    for token in stream_answer(api_key, model, messages):
                        full_answer += token
                        answer_placeholder.markdown(
                            format_citations(full_answer),
                            unsafe_allow_html=True,
                        )
                    answer = full_answer
                    pipeline.update(
                        label="RAG pipeline complete",
                        state="complete",
                        expanded=False,
                    )
            except Exception as exc:
                error = str(exc)

        if error:
            st.warning(f"OpenRouter request failed: {error}")
            render_sources_grid(results_ui, expanded=True)
            state.messages.append(
                {
                    "role": "assistant",
                    "content": f"_The API request failed ({error}). Retrieved sources are shown below._",
                    "sources": results_ui,
                    "sources_expanded": True,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
                unsafe_allow_html=True,
            )
            return

        state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": results_ui,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        render_sources_grid(results_ui)
        st.markdown(
            f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
            unsafe_allow_html=True,
        )
        return

    if intent == "summary":
        # First 3 chunks per file + up to 4 evenly spaced from the remainder
        summary_chunks = select_summary_chunks(state.chunks)
        retrieved = [(c, 1.0) for c in summary_chunks]
        latency_ms = (time.time() - t0) * 1000
        results_for_llm = sorted(
            retrieved,
            key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
        )
        results_ui = retrieved
        error = None
        answer = ""

        if not api_key or not api_key.strip():
            error = MISSING_KEY_ERROR
        else:
            try:
                answer_placeholder = st.empty()
                full_answer = ""
                with st.status("Running RAG pipeline", expanded=True) as pipeline:
                    pipeline.write(
                        f'<div class="pipeline-note">Intent: {intent} (document overview)</div>',
                        unsafe_allow_html=True,
                    )
                    pipeline.write(
                        '<div class="pipeline-note">Streaming grounded answer from OpenRouter ...</div>',
                        unsafe_allow_html=True,
                    )
                    for token in stream_answer(
                        api_key,
                        model,
                        build_messages(question, results_for_llm, state.chunks),
                    ):
                        full_answer += token
                        answer_placeholder.markdown(
                            format_citations(full_answer),
                            unsafe_allow_html=True,
                        )
                    answer = full_answer
                    pipeline.update(
                        label="RAG pipeline complete",
                        state="complete",
                        expanded=False,
                    )
            except Exception as exc:
                error = str(exc)

        if error:
            st.warning(f"OpenRouter request failed: {error}")
            render_sources_grid(results_ui, expanded=True)
            state.messages.append(
                {
                    "role": "assistant",
                    "content": f"_The API request failed ({error}). Retrieved sources are shown below._",
                    "sources": results_ui,
                    "sources_expanded": True,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
                unsafe_allow_html=True,
            )
            return

        state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": results_ui,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        render_sources_grid(results_ui)
        st.markdown(
            f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
            unsafe_allow_html=True,
        )
        return

    # ---- intent == "qa": BM25 + RRF ----
    if not api_key or not api_key.strip():
        error = MISSING_KEY_ERROR
        retrieved = []
        latency_ms = (time.time() - t0) * 1000
    else:
        fused = rrf_fusion(
            state.index,
            standalone_query,
            query_variants,
        )
        retrieved = fused
        latency_ms = (time.time() - t0) * 1000
        error = None

    # Sort for LLM reading order; keep RRF score order for UI
    results_for_llm = sorted(
        retrieved,
        key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
    )

    # ---- Assistant response ----
    with st.chat_message("assistant"):
        if not retrieved:
            st.markdown(FALLBACK_ANSWER)
            state.messages.append(
                {
                    "role": "assistant",
                    "content": FALLBACK_ANSWER,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
                unsafe_allow_html=True,
            )
            return

        # Live RAG pipeline status
        answer_placeholder = st.empty()
        full_answer = ""

        with st.status("Running RAG pipeline", expanded=True) as pipeline:
            pipeline.write(
                f'<div class="pipeline-note">Rewritten query: "{standalone_query}"</div>',
                unsafe_allow_html=True,
            )
            pipeline.write(
                f'<div class="pipeline-note">Detected intent: {intent}</div>',
                unsafe_allow_html=True,
            )
            pipeline.write(
                f'<div class="pipeline-note">Multi-query BM25 + RRF fusion ... '
                f'Found {len(retrieved)} chunks in {latency_ms:.1f} ms</div>',
                unsafe_allow_html=True,
            )
            pipeline.write(
                '<div class="pipeline-note">Ordering context by document and page ...</div>',
                unsafe_allow_html=True,
            )
            pipeline.write(
                '<div class="pipeline-note">Streaming grounded answer from OpenRouter ...</div>',
                unsafe_allow_html=True,
            )

            error = None
            try:
                # Live token streaming with formatted citations
                for token in stream_answer(
                    api_key,
                    model,
                    build_messages(question, results_for_llm, state.chunks),
                ):
                    full_answer += token
                    answer_placeholder.markdown(
                        format_citations(full_answer),
                        unsafe_allow_html=True,
                    )
                answer = full_answer
            except Exception as exc:
                error = str(exc)

            if error:
                pipeline.update(
                    label="RAG pipeline failed",
                    state="error",
                    expanded=True,
                )
            else:
                pipeline.update(
                    label="RAG pipeline complete",
                    state="complete",
                    expanded=False,
                )

        # Handle errors after pipeline
        if error:
            st.warning(f"OpenRouter request failed: {error}")
            render_sources_grid(retrieved, expanded=True)
            state.messages.append(
                {
                    "role": "assistant",
                    "content": f"_The API request failed ({error}). Retrieved sources are shown below._",
                    "sources": retrieved,
                    "sources_expanded": True,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
                unsafe_allow_html=True,
            )
            return

        # Sources grid (RRF score order)
        render_sources_grid(retrieved)

        # Persist assistant message (raw text; citations formatted on render)
        state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": retrieved,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        st.markdown(
            f'<span class="ts-caption">{datetime.now().strftime("%H:%M")}</span>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
