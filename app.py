"""Lightweight Document Q&A (RAG) app — modern dark theme, live streaming, zero model downloads.

Stack:
- Streamlit           UI
- NumPy BM25          local retrieval (no GPU, no torch, no model downloads)
- OpenRouter          free LLM for grounded answer generation + query rewriting

Run:  streamlit run app.py
"""

from __future__ import annotations

import base64
import html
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
2. After every claim, add an inline citation in the exact format [Filename, Page X], taking the filename and page number from the context headers.
3. If the CONTEXT does not contain the answer, reply only with: I could not find the answer to that in the uploaded documents.
4. If sources disagree, say so and cite both.

Answer style (Claude-like and compact):
- Open with a one-sentence direct answer, then the supporting detail. Never restate the question or add filler.
- Structure longer answers with short bold labels or at most 2-3 markdown headings (## / ###).
- Use tight bullet lists for steps, features, or tradeoffs; use a small table only when comparing several items.
- When the context evaluates an option, include a compact "Pros" and "Cons" bullet list. Never invent pros or cons the context does not support.
- Keep paragraphs to 1-3 sentences, avoid excess blank lines, and make every sentence add information.
- Write mostly in your own words; short quotes are fine."""

REWRITE_SYSTEM_PROMPT = """You are a query intelligence assistant. Given a conversation history and a new user question, produce a JSON object with:
1. "standalone_query": a typo-corrected, self-contained search query that resolves pronouns and follow-ups (e.g., "explain the second one" -> "explain Experienced Artist in the music analogy").
2. "intent": one of "metadata", "summary", or "qa".
   - "metadata": questions about document inventory, page counts, file names, total chunks.
   - "summary": requests to summarize, overview, or key topics of the documents.
   - "qa": standard analytical questions about document content.
3. "query_variants": 2-3 concise keyword/synonym variations of standalone_query to improve keyword recall.

Respond ONLY with valid JSON, no markdown fences, no extra text."""

# ---------------------------------------------------------------------------
# CSS — clean modern dark theme (Streamlit renders LaTeX with KaTeX)
# ---------------------------------------------------------------------------
ANIMATION_CSS = """
<style>
/* ============================================================
   Claude-inspired warm dark theme
   ============================================================ */
.stApp {
  background: #1F1E1D;
  color: #E8E6E1;
}

/* Hide Streamlit chrome */
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
#MainMenu,
footer,
.stDecoration {
  display: none !important;
}

/* Layout */
.main .block-container {
  max-width: 760px;
  margin: 0 auto;
  padding-top: 1.6rem;
  padding-bottom: 5.5rem;
}

/* Typography */
html, body, [class*="css"] {
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}

.app-title {
  font-size: 1.55rem;
  font-weight: 600;
  letter-spacing: -0.015em;
  margin: 0 0 4px 0;
  color: #F4F2ED;
}
.app-subtitle {
  font-size: 0.84rem;
  color: #A8A29A;
  margin: 0 0 16px 0;
}
.empty-state {
  text-align: center;
  color: #D8D4CC;
  font-family: ui-serif, Georgia, "Times New Roman", serif;
  font-size: 1.4rem;
  margin: 8vh 0 1.25rem 0;
}

/* KPI line */
.kpi-row {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 0.7rem;
  color: #7E786F;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 0 0 12px 0;
}
.kpi-row b { color: #A8A29A; font-weight: 500; }
.kpi-sep { color: #4A4741; }

/* Sidebar */
[data-testid="stSidebar"] {
  background: #191816 !important;
  border-right: 1px solid #2E2C29;
}
[data-testid="stSidebar"] * { color: #D8D4CC; }
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
  font-size: 0.7rem !important;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  color: #A8A29A !important;
  font-weight: 600 !important;
}
[data-testid="stSidebar"] .stButton { margin-bottom: 4px; }

/* Buttons */
.stButton > button {
  border-radius: 8px !important;
  border: 1px solid #3A3835 !important;
  background: transparent !important;
  color: #E8E6E1 !important;
  font-size: 0.82rem !important;
  padding: 0.42rem 0.9rem !important;
  transition: background 0.15s ease, border-color 0.15s ease !important;
}
.stButton > button:hover {
  background: #2D2C29 !important;
  border-color: #4A4741 !important;
}
.stButton > button[kind="primary"] {
  background: #D97757 !important;
  border-color: #D97757 !important;
  color: #1F1E1D !important;
}
.stButton > button[kind="primary"]:hover {
  background: #E08A6D !important;
  border-color: #E08A6D !important;
}

/* Inputs */
.stTextInput input, .stTextArea textarea {
  background: #262522 !important;
  border: 1px solid #3A3835 !important;
  border-radius: 8px !important;
  color: #E8E6E1 !important;
}
.stTextInput input:focus, .stTextArea textarea:focus {
  border-color: #D97757 !important;
  box-shadow: none !important;
}

/* File uploader */
[data-testid="stFileUploaderDropzone"] {
  background: #262522 !important;
  border: 1px dashed #3A3835 !important;
  border-radius: 10px !important;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: #D97757 !important;
}

/* Alerts */
.stAlert, .stSuccess, .stWarning, .stError {
  border-radius: 10px !important;
  border: 1px solid #3A3835 !important;
  background: #262522 !important;
}

/* Chat messages */
[data-testid="stChatMessage"] {
  background: transparent !important;
  border: none !important;
  padding: 0.05rem 0 0.3rem 0 !important;
}
[data-testid^="stChatMessageAvatar"] { display: none !important; }

/* Assistant prose: Claude-like serif, compact rhythm */
[data-testid="stChatMessage"] .stMarkdown p,
[data-testid="stChatMessage"] .stMarkdown li,
[data-testid="stChatMessage"] .stMarkdown h1,
[data-testid="stChatMessage"] .stMarkdown h2,
[data-testid="stChatMessage"] .stMarkdown h3 {
  font-family: ui-serif, Georgia, "Times New Roman", serif;
  color: #EDEAE4;
  line-height: 1.62;
}
[data-testid="stChatMessage"] .stMarkdown p {
  font-size: 1rem;
  margin: 0.28rem 0;
}
[data-testid="stChatMessage"] .stMarkdown h1 {
  font-size: 1.3rem;
  margin: 0.55rem 0 0.2rem 0;
}
[data-testid="stChatMessage"] .stMarkdown h2 {
  font-size: 1.14rem;
  margin: 0.5rem 0 0.18rem 0;
}
[data-testid="stChatMessage"] .stMarkdown h3 {
  font-size: 1.02rem;
  margin: 0.45rem 0 0.15rem 0;
}
[data-testid="stChatMessage"] .stMarkdown ul,
[data-testid="stChatMessage"] .stMarkdown ol {
  margin: 0.2rem 0 0.35rem 0;
  padding-left: 1.2rem;
}
[data-testid="stChatMessage"] .stMarkdown li { margin: 0.06rem 0; }
[data-testid="stChatMessage"] .stMarkdown table {
  margin: 0.35rem 0;
  font-size: 0.85rem;
}
[data-testid="stChatMessage"] .stMarkdown th,
[data-testid="stChatMessage"] .stMarkdown td {
  padding: 4px 8px;
}
[data-testid="stChatMessage"] .stMarkdown code { font-size: 0.82em; }
[data-testid="stChatMessage"] .stMarkdown hr { margin: 0.5rem 0; }

/* User bubble */
.user-bubble {
  background: #2D2C29;
  border: 1px solid #3A3835;
  border-radius: 16px;
  padding: 8px 13px;
  margin-left: auto;
  width: fit-content;
  max-width: 85%;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
  font-size: 0.93rem;
  line-height: 1.45;
  color: #F1EEE8;
}

/* Timestamps */
.ts-caption {
  font-size: 0.66rem;
  color: #6E685F;
  margin: 0 0 2px 0;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}

/* Sources expander */
[data-testid="stExpander"] {
  border: none !important;
  background: transparent !important;
  margin: 0 !important;
}
[data-testid="stExpander"] summary {
  font-size: 0.76rem !important;
  color: #A8A29A !important;
  padding: 3px 0 !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
[data-testid="stExpander"] summary:hover { color: #E8E6E1 !important; }

/* Source cards */
.source-card {
  background: #262522;
  border: 1px solid #33312D;
  border-radius: 10px;
  padding: 10px 12px;
  margin: 4px 0;
  transition: border-color 0.15s ease;
}
.source-card:hover { border-color: #4A4741; }
.source-head {
  display: flex;
  align-items: center;
  gap: 6px;
  flex-wrap: wrap;
  font-size: 0.78rem;
  color: #D8D4CC;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
.source-score {
  margin-left: auto;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.66rem;
  color: #7E786F;
}
.source-text {
  margin-top: 6px;
  font-size: 0.8rem;
  color: #A8A29A;
  white-space: pre-wrap;
  line-height: 1.5;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
.page-badge {
  background: #1F1E1D;
  border: 1px solid #3A3835;
  color: #A8A29A;
  border-radius: 6px;
  padding: 1px 6px;
  font-size: 0.66rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  white-space: nowrap;
}

/* Citation pills */
.cite-pill {
  display: inline-block;
  background: #2A2926;
  border: 1px solid #3A3835;
  color: #B9B3A9;
  border-radius: 5px;
  padding: 0 5px;
  font-size: 0.7rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin: 0 2px;
  vertical-align: baseline;
  white-space: nowrap;
}

/* Minimal activity line (Claude/Codex style) */
.activity {
  display: flex;
  align-items: center;
  gap: 8px;
  padding: 1px 0 7px 0;
  font-size: 0.8rem;
  color: #A8A29A;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
.activity-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #D97757;
  animation: activityPulse 1.2s ease-in-out infinite;
}
@keyframes activityPulse {
  0%, 100% { opacity: 0.35; transform: scale(0.85); }
  50%      { opacity: 1; transform: scale(1); }
}
.activity-detail {
  color: #6E685F;
  font-size: 0.7rem;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  margin-left: 2px;
}

/* Chat composer */
[data-testid="stChatInput"] {
  background: #262522 !important;
  border: 1px solid #3A3835 !important;
  border-radius: 14px !important;
  padding: 2px 4px !important;
  box-shadow: none !important;
  outline: none !important;
}
/* Single field: strip every nested border, outline and shadow. */
[data-testid="stChatInput"] *,
[data-testid="stChatInput"] *:focus,
[data-testid="stChatInput"] *:focus-visible {
  border: none !important;
  outline: none !important;
  box-shadow: none !important;
}
[data-testid="stChatInput"]:focus-within {
  border-color: #4A4741 !important;
}
[data-testid="stChatInput"] textarea {
  background: transparent !important;
  color: #E8E6E1 !important;
  font-size: 0.94rem !important;
}
[data-testid="stChatInputSubmitButton"] {
  background: #D97757 !important;
  color: #1F1E1D !important;
  border: none !important;
  border-radius: 10px !important;
}
[data-testid="stChatInputSubmitButton"]:hover {
  background: #E08A6D !important;
}

/* Action buttons (scoped by container key) */
[class*="st-key-actions_"] .stButton > button {
  width: 26px !important;
  height: 26px !important;
  min-height: 26px !important;
  padding: 0 !important;
  border: 1px solid transparent !important;
  background: transparent !important;
  color: #7E786F !important;
  font-size: 0.9rem !important;
  border-radius: 6px !important;
  transition: all 0.15s ease !important;
}
[class*="st-key-actions_"] .stButton > button:hover {
  background: #2D2C29 !important;
  color: #E8E6E1 !important;
}
.action-btn {
  background: transparent;
  border: 1px solid transparent;
  color: #7E786F;
  font-size: 0.85rem;
  width: 26px;
  height: 26px;
  padding: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border-radius: 6px;
  cursor: pointer;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
}
.action-btn:hover {
  color: #E8E6E1;
  background: #2D2C29;
}

/* Streaming caret */
@keyframes caretBlink {
  0%, 49% { opacity: 1; }
  50%, 100% { opacity: 0; }
}
.stream-caret {
  display: inline-block;
  width: 2px;
  height: 1.05em;
  background: #D97757;
  margin-left: 2px;
  vertical-align: -2px;
  animation: caretBlink 1s step-end infinite;
}

/* Sidebar document list */
.doc-item {
  display: flex;
  justify-content: space-between;
  gap: 8px;
  padding: 3px 0;
  font-size: 0.78rem;
  color: #D8D4CC;
  border-bottom: 1px solid #2A2926;
}
.doc-item:last-child { border-bottom: none; }
.doc-count {
  color: #7E786F;
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 0.7rem;
}

/* Message actions: fade in on hover */
[class*="st-key-actions_"] .stButton > button,
[class*="st-key-actions_"] .action-btn {
  opacity: 0.65;
  transition: opacity 0.15s ease;
}
[class*="st-key-actions_"]:hover .stButton > button,
[class*="st-key-actions_"]:hover .action-btn {
  opacity: 1;
}

/* KaTeX */
.katex { font-size: 1.02em; }
.katex-display {
  overflow-x: auto;
  overflow-y: hidden;
  padding: 4px 0;
  margin: 0.6rem 0 !important;
  text-align: left !important;
}

/* Rhythm */
.main [data-testid="stVerticalBlock"] { gap: 0.22rem !important; }
.element-container:empty { display: none !important; }
.stDivider > div { border-color: #2E2C29 !important; margin: 0.35rem 0 !important; }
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

CITATION_RE = re.compile(r"\[\s*([^\[\]]+?)\s*,\s*Page\s*(\d+)\s*\]")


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


def normalize_math(text: str) -> str:
    """Convert the LaTeX variants models emit into $...$ / $$...$$ for KaTeX.

    Existing math segments and TeX line-break spacing are protected first, so
    they are never re-wrapped or corrupted.
    """
    protected: list[str] = []

    def _protect(match: re.Match) -> str:
        protected.append(match.group(0))
        return f"\x00P{len(protected) - 1}\x00"

    # TeX line-break spacing such as \\[2pt] must survive delimiter conversion.
    text = re.sub(
        r"\\\\\[\s*\d*\.?\d+\s*(?:pt|mm|cm|em|ex|in)\s*\]", _protect, text
    )

    # Standard delimiters.
    text = re.sub(
        r"\\\[(.*?)\\\]",
        lambda m: f"$$\n{m.group(1).strip()}\n$$",
        text,
        flags=re.DOTALL,
    )
    text = re.sub(
        r"\\\((.*?)\\\)",
        lambda m: f"${m.group(1).strip()}$",
        text,
        flags=re.DOTALL,
    )

    # Protect already-valid math so the bare-delimiter rules cannot touch it.
    text = re.sub(r"\$\$.*?\$\$", _protect, text, flags=re.DOTALL)
    text = re.sub(r"\$[^$\n]+?\$", _protect, text)

    # Bare environments, e.g. \begin{aligned} ... \end{aligned}.
    text = re.sub(
        r"(\\begin\{[a-zA-Z*]+\}.*?\\end\{[a-zA-Z*]+\})",
        lambda m: f"\n$$\n{m.group(1)}\n$$\n",
        text,
        flags=re.DOTALL,
    )

    # Bare [ ... ] LaTeX (skip anything holding a protected segment).
    def _bracket(match: re.Match) -> str:
        body = match.group(1).strip()
        if body.startswith("$"):
            # Already math (e.g. an environment wrapped just above): drop the
            # surrounding brackets instead of nesting delimiters.
            return body
        if "\x00" in body:
            return match.group(0)
        display = "\\begin" in body or "\n" in body or len(body) > 100
        return f"$$\n{body}\n$$" if display else f"${body}$"

    text = re.sub(
        r"\[\s*([^\[\]]*?(?:\\|[_^])[^\[\]]*?)\s*\](?!\s*\()",
        _bracket,
        text,
        flags=re.DOTALL,
    )

    # Bare ( ... ) inline LaTeX with a clear math signal.
    def _paren(match: re.Match) -> str:
        body = match.group(1).strip()
        if "\x00" in body:
            return match.group(0)
        return f"${body}$"

    text = re.sub(
        r"\(\s*([^()\n]*?(?:\\|_(?=[^()\n]*[=^+]))[^()\n]*?)\s*\)",
        _paren,
        text,
    )

    for i, value in enumerate(protected):
        text = text.replace(f"\x00P{i}\x00", value)
    return text


def format_citations(text: str) -> str:
    """Style [Filename, Page X] citations and normalize LaTeX for KaTeX."""
    citations: list[str] = []

    def _keep(match: re.Match) -> str:
        citations.append(
            f'<span class="cite-pill">'
            f'[{match.group(1).strip()}, Page {match.group(2)}]</span>'
        )
        return f"\x00C{len(citations) - 1}\x00"

    # Protect citations so math normalization cannot mistake them for math.
    text = CITATION_RE.sub(_keep, text)
    text = re.sub(r"\](\s+)([,.\!?;:])", r"]\2", text)
    text = normalize_math(text)
    for i, span in enumerate(citations):
        text = text.replace(f"\x00C{i}\x00", span)
    # Tighten punctuation after the restored citation spans:
    # "[file.pdf, Page 9] ." -> "[file.pdf, Page 9]."
    text = re.sub(r"(</span>)\s+([,.\!?;:])", r"\1\2", text)
    return text


REFUSAL_PREFIXES = (
    "i could not",
    "i couldn't",
    "i cannot",
    "i can't",
    "the context does not",
    "the provided context does not",
)


def normalize_answer(text: str) -> str:
    """Force the exact fallback sentence when the model refuses in its own words."""
    stripped = text.strip()
    if not stripped or CITATION_RE.search(stripped) or len(stripped) > 320:
        return stripped
    if stripped.lower().startswith(REFUSAL_PREFIXES):
        return FALLBACK_ANSWER
    return stripped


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
    state = st.session_state.rag_state
    # Repair empty assistant turns persisted by earlier app versions.
    for message in state.messages:
        if message.get("role") == "assistant" and not message.get("content", "").strip():
            message["content"] = FALLBACK_ANSWER
    return state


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
    file_word = "file" if unique_files == 1 else "files"
    st.markdown(
        f'<div class="kpi-row">'
        f'<span><b>{unique_files}</b> {file_word}</span>'
        f'<span class="kpi-sep">·</span>'
        f'<span><b>{len(state.chunks)}</b> chunks</span>'
        f'<span class="kpi-sep">·</span>'
        f'<span>BM25 · NumPy</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_source_card(chunk: Chunk, score: float) -> None:
    st.markdown(
        f'<div class="source-card">'
        f'<div class="source-head">'
        f'<span>{html.escape(chunk.filename)}</span>'
        f'<span class="page-badge">Page {chunk.page}</span>'
        f'<span class="source-score">score {score:.3f}</span>'
        f'</div>'
        f'<div class="source-text">{html.escape(chunk.text)}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )


def render_sources_panel(retrieved: list[tuple[Chunk, float]], expanded: bool = False) -> None:
    count = len(retrieved)
    with st.expander(f"Sources ({count})", expanded=expanded):
        cols = st.columns(2)
        for i, (chunk, score) in enumerate(retrieved):
            with cols[i % 2]:
                render_source_card(chunk, score)


def render_copy_button(text: str) -> None:
    """A clipboard button that works without a custom component.

    The text is base64-encoded so it is safe inside the HTML attribute; the
    inline handler copies it with the Clipboard API and falls back to
    execCommand for older browsers.
    """
    payload = base64.b64encode(text.encode("utf-8")).decode("ascii")
    st.markdown(
        '<button class="action-btn" title="Copy answer" '
        'onclick="var b=this;(function(t){'
        "if(navigator.clipboard){navigator.clipboard.writeText(t)}"
        "else{var a=document.createElement('textarea');a.value=t;"
        "document.body.appendChild(a);a.select();document.execCommand('copy');a.remove()}"
        "b.innerText='✓';b.title='Copied'"
        f"}})(atob('{payload}'))\">⧉</button>",
        unsafe_allow_html=True,
    )


def retry_last(state: AppState) -> None:
    """Drop the last answer and re-ask its question."""
    while state.messages and state.messages[-1]["role"] == "assistant":
        state.messages.pop()
    if state.messages and state.messages[-1]["role"] == "user":
        st.session_state["pending_question"] = state.messages.pop()["content"]
    st.rerun()


def edit_last(state: AppState) -> None:
    """Load the last question into an editable draft."""
    last_user = next((m for m in reversed(state.messages) if m["role"] == "user"), None)
    if last_user:
        st.session_state["edit_draft"] = last_user["content"]
    st.rerun()


def render_message_actions(text: str, key_prefix: str, state: AppState) -> None:
    # The container key becomes a CSS class (st-key-actions_<prefix>) that
    # reliably scopes the icon-button styling in every Streamlit version.
    with st.container(key=f"actions_{key_prefix}"):
        col_copy, col_retry, col_edit, _ = st.columns([1, 1, 1, 15])
        with col_copy:
            render_copy_button(text)
        with col_retry:
            if st.button("↻", key=f"retry_{key_prefix}", help="Retry this question"):
                retry_last(state)
        with col_edit:
            if st.button("✎", key=f"edit_{key_prefix}", help="Edit this question"):
                edit_last(state)


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon=":material/description:", layout="wide")
    st.markdown(ANIMATION_CSS, unsafe_allow_html=True)
    state = get_state()

    # ---- Header ----
    st.markdown(
        '<h1 class="app-title">Document Q&A</h1>'
        '<p class="app-subtitle">Ask questions across your PDF, DOCX and TXT files. '
        'Retrieval runs locally with BM25; answers are written by a free OpenRouter model.</p>',
        unsafe_allow_html=True,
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

        if state.chunks:
            file_counts: dict[str, int] = {}
            for c in state.chunks:
                file_counts[c.filename] = file_counts.get(c.filename, 0) + 1
            with st.expander(f"Indexed files ({len(file_counts)})", expanded=False):
                for name, count in sorted(file_counts.items()):
                    st.markdown(
                        f'<div class="doc-item"><span>{html.escape(name)}</span>'
                        f'<span class="doc-count">{count}</span></div>',
                        unsafe_allow_html=True,
                    )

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

    if not state.messages:
        st.markdown(
            '<div class="empty-state">What would you like to know?</div>',
            unsafe_allow_html=True,
        )
        if not st.session_state.get("pending_question"):
            suggestions = (
                "Summarize the documents",
                "What are the key topics?",
                "How many pages are indexed?",
            )
            for suggestion in suggestions:
                if st.button(suggestion, key=f"suggest_{suggestion}"):
                    st.session_state["pending_question"] = suggestion
                    st.rerun()

    # ---- Render chat history strictly once ----
    for idx, message in enumerate(state.messages):
        role = message["role"]
        raw_content = message["content"]
        content = format_citations(raw_content) if role == "assistant" else raw_content
        ts = message.get("ts", "")
        sources = message.get("sources")
        sources_expanded = message.get("sources_expanded", False)

        with st.chat_message(role):
            if role == "user":
                st.markdown(
                    f'<div class="user-bubble">{html.escape(raw_content)}</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(content, unsafe_allow_html=True)
            if ts:
                st.markdown(
                    f'<div class="ts-caption">{ts}</div>',
                    unsafe_allow_html=True,
                )
            if sources:
                render_sources_panel(sources, expanded=sources_expanded)
            # Actions only on the most recent, non-empty assistant answer
            if role == "assistant" and idx == len(state.messages) - 1 and raw_content.strip():
                render_message_actions(raw_content, f"hist_{idx}", state)

    # ---- Edit mode: show a prefilled draft instead of the chat input ----
    draft = st.session_state.pop("edit_draft", None)
    if draft is not None:
        edited = st.text_area("Edit your question", value=draft, height=80)
        col_send, col_cancel, _ = st.columns([1, 1, 6])
        if col_send.button("Send", type="primary"):
            if edited.strip():
                # Replace the turn being edited instead of appending a new one.
                while state.messages and state.messages[-1]["role"] == "assistant":
                    state.messages.pop()
                if state.messages and state.messages[-1]["role"] == "user":
                    state.messages.pop()
                st.session_state["pending_question"] = edited.strip()
                st.rerun()
        if col_cancel.button("Cancel"):
            st.rerun()
        return

    # ---- New query (typed, retried, or resubmitted) ----
    question = st.chat_input("Ask anything about your documents...")
    if not question:
        question = st.session_state.pop("pending_question", None)
    if not question:
        return

    # Append user message and render it once
    state.messages.append(
        {"role": "user", "content": question, "ts": datetime.now().strftime("%H:%M")}
    )
    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-bubble">{html.escape(question)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )

    api_key = get_api_key(api_key_input)

    # ---- Assistant turn ----
    with st.chat_message("assistant"):
        activity_placeholder = st.empty()
        answer_placeholder = st.empty()

        def set_activity(text: str, detail: str = "") -> None:
            detail_html = (
                f'<span class="activity-detail">{html.escape(detail)}</span>'
                if detail
                else ""
            )
            activity_placeholder.markdown(
                f'<div class="activity">'
                f'<span class="activity-dot"></span>'
                f'<span class="activity-text">{html.escape(text)}</span>'
                f'{detail_html}</div>',
                unsafe_allow_html=True,
            )

        full_answer = ""
        error = None
        retrieved: list[tuple[Chunk, float]] = []
        results_for_llm: list[tuple[Chunk, float]] = []
        results_ui: list[tuple[Chunk, float]] = []
        standalone_query = question
        intent = "qa"
        query_variants = [question]
        latency_ms = 0.0

        try:
            # ---- Step 1: query rewrite ----
            set_activity("Rewriting query", "resolving pronouns & typos")
            rewrite = rewrite_question(question, state.messages[:-1], api_key, model)
            standalone_query = rewrite["standalone_query"]
            intent = rewrite["intent"]
            query_variants = rewrite["query_variants"]

            # ---- Step 2: retrieve / route by intent ----
            set_activity("Searching chunks", f"intent: {intent}")
            t0 = time.time()

            if intent == "metadata":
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
                results_for_llm = results_ui
                retrieved = results_ui
                set_activity("Reading file inventory", f"{len(file_info)} file(s) · {len(state.chunks)} chunks · {latency_ms:.0f} ms")

            elif intent == "summary":
                summary_chunks = select_summary_chunks(state.chunks)
                retrieved = [(c, 1.0) for c in summary_chunks]
                latency_ms = (time.time() - t0) * 1000
                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Selecting overview chunks", f"{len(summary_chunks)} chunks · {latency_ms:.0f} ms")

            else:
                # Always retrieve so sources can be shown even without an API key.
                fused = rrf_fusion(
                    state.index,
                    standalone_query,
                    query_variants,
                )
                retrieved = fused
                latency_ms = (time.time() - t0) * 1000

                if not api_key or not api_key.strip():
                    error = MISSING_KEY_ERROR

                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Fusing results with RRF", f"{len(retrieved)} chunk{'' if len(retrieved) == 1 else 's'} · {latency_ms:.0f} ms")

            if not error:
                # ---- Step 3: order context ----
                set_activity("Ordering context", "by document, page and chunk")
                # ---- Step 4: generate ----
                set_activity("Writing answer", model)

            if not retrieved:
                st.markdown(FALLBACK_ANSWER)
                answer = FALLBACK_ANSWER
            elif not api_key or not api_key.strip():
                error = MISSING_KEY_ERROR
            else:
                first_token = True
                for token in stream_answer(
                    api_key,
                    model,
                    build_messages(question, results_for_llm, state.chunks),
                ):
                    if first_token:
                        # The streaming text is the indicator now.
                        activity_placeholder.empty()
                        first_token = False
                    full_answer += token
                    answer_placeholder.markdown(
                        format_citations(full_answer)
                        + '<span class="stream-caret"></span>',
                        unsafe_allow_html=True,
                    )
                answer = normalize_answer(full_answer)
                # Final render without the streaming caret.
                answer_placeholder.markdown(
                    format_citations(answer),
                    unsafe_allow_html=True,
                )
                if not answer.strip():
                    error = "The model returned an empty answer. Try again or switch models."

            activity_placeholder.empty()

        except Exception as exc:
            error = str(exc)
            activity_placeholder.empty()

        # ---- Error handling ----
        if error:
            if error == MISSING_KEY_ERROR:
                st.warning(error)
                note = f"_{error} Retrieved sources are shown below._"
            else:
                st.warning(f"OpenRouter request failed: {error}")
                note = f"_The API request failed ({error}). Retrieved sources are shown below._"
            if results_ui:
                render_sources_panel(results_ui, expanded=True)
            state.messages.append(
                {
                    "role": "assistant",
                    "content": note,
                    "sources": results_ui,
                    "sources_expanded": True,
                    "ts": datetime.now().strftime("%H:%M"),
                }
            )
            st.markdown(
                f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
                unsafe_allow_html=True,
            )
            return

        # ---- Sources panel ----
        sources_expanded = False
        if results_ui:
            # Auto-expand sources when the LLM couldn't find an answer,
            # so users can see what WAS retrieved even if the model refused.
            sources_expanded = answer.strip() == FALLBACK_ANSWER
            render_sources_panel(results_ui, expanded=sources_expanded)

        # When LLM refused to answer but chunks were retrieved, show a note
        # with the retrieved chunk count so users know what was found.
        if results_ui and answer.strip() == FALLBACK_ANSWER:
            st.info(
                f"Retrieved {len(results_ui)} relevant chunk(s) from your documents, "
                "but the model couldn't synthesize an answer from them. "
                "Expand Sources below to see the retrieved passages."
            )

        # ---- Persist assistant message (raw text; citations formatted on render) ----
        state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": results_ui,
                "sources_expanded": sources_expanded,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        render_message_actions(answer, "live", state)
        st.markdown(
            f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
