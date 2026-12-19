"""Lightweight Document Q&A (RAG) app — modern dark theme, live streaming, zero model downloads.

Stack:
- Streamlit           UI
- NumPy BM25          local retrieval (no GPU, no torch, no model downloads)
- OpenRouter          free LLM for grounded answer generation + query rewriting

Run:  streamlit run app.py
"""

from __future__ import annotations

import html
import io
import ipaddress
import re
import socket
import time
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from datetime import datetime
from urllib.parse import urldefrag, urljoin, urlparse

import numpy as np
import streamlit as st
from docx import Document
from pypdf import PdfReader

from llm import (
    MISSING_KEY_ERROR,
    PROVIDERS,
    SYSTEM_PROMPT,
    build_messages,
    embed_texts,
    get_api_key,
    plan_query,
    rewrite_question,
    stream_answer,
)
from retrieval import (
    BM25Index,
    Chunk,
    dense_ranking,
    fuse_rankings,
    rerank,
    rrf_fusion,
    select_summary_chunks,
)
from storage import AppState, load_state, save_state
from telemetry import get_logger
from text_utils import (
    FALLBACK_ANSWER,
    format_citations,
    normalize_answer,
    normalize_math,
)
from ui import (
    ANIMATION_CSS,
    LIGHT_CSS,
    SPARKLE_SVG,
    render_kpi_strip,
    render_message_actions,
    render_sources_panel,
)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Any OpenAI-compatible endpoint works: cloud or local.
CHUNK_WORDS = 350
CHUNK_OVERLAP_WORDS = 60

# Local persistence (gitignored). No API keys are ever written here.

# Web documentation ingestion
FETCH_TIMEOUT = 10
MAX_PAGE_BYTES = 2_000_000
MAX_CRAWL_PAGES = 30
MAX_SITEMAP_URLS = 300
WEB_CHUNK_WORDS = 220
WEB_CHUNK_OVERLAP = 40
CRAWL_DELAY = 0.15
USER_AGENT = "DocumentQA/1.0 (+local RAG app)"




# ---------------------------------------------------------------------------
# CSS — clean modern dark theme (Streamlit renders LaTeX with KaTeX)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Light theme overrides
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------




# ---------------------------------------------------------------------------
# Tokenization (BM25)
# ---------------------------------------------------------------------------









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


def chunk_pages(
    pages: list[tuple[int, str]],
    filename: str,
    size: int = CHUNK_WORDS,
    overlap: int = CHUNK_OVERLAP_WORDS,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page_number, text in pages:
        words = text.split()
        if not words:
            continue
        for idx, piece in enumerate(chunk_words(words, size, overlap)):
            body = " ".join(piece).strip()
            if body:
                chunks.append(
                    Chunk(text=body, filename=filename, page=page_number, chunk_id=idx)
                )
    return chunks


# ---------------------------------------------------------------------------
# Web documentation ingestion (stdlib only)
# ---------------------------------------------------------------------------
SKIP_TAGS = {
    "script", "style", "noscript", "nav", "header", "footer", "aside",
    "form", "svg", "button", "select", "option", "iframe",
}
BLOCK_TAGS = {
    "p", "div", "section", "article", "main", "li", "ul", "ol", "br", "pre",
    "table", "tr", "td", "th", "blockquote", "dd", "dt", "figure", "figcaption",
}


class DocsHTMLParser(HTMLParser):
    """Extract a title, readable sections and links from documentation HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title = ""
        self.links: list[str] = []
        self.sections: list[tuple[str, str]] = []
        self._skip = 0
        self._in_title = False
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._heading = ""
        self._body: list[str] = []

    def _flush(self) -> None:
        body = re.sub(r"\s+", " ", " ".join(self._body)).strip()
        if body:
            self.sections.append((self._heading or "Introduction", body))
        self._body = []

    def handle_starttag(self, tag, attrs):
        if tag in SKIP_TAGS:
            self._skip += 1
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = True
        elif tag in ("h1", "h2", "h3", "h4"):
            self._flush()
            self._heading_tag = tag
            self._heading_parts = []
        elif tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)
        elif tag in BLOCK_TAGS:
            self._body.append(" ")

    def handle_endtag(self, tag):
        if tag in SKIP_TAGS:
            self._skip = max(0, self._skip - 1)
            return
        if self._skip:
            return
        if tag == "title":
            self._in_title = False
        elif tag == self._heading_tag:
            self._heading = re.sub(r"\s+", " ", " ".join(self._heading_parts)).strip()
            self._heading_tag = None
        elif tag in BLOCK_TAGS:
            self._body.append(" ")

    def handle_data(self, data):
        if self._skip:
            return
        if self._in_title:
            self.title += data
        elif self._heading_tag:
            self._heading_parts.append(data)
        else:
            self._body.append(data)

    def close(self):
        super().close()
        self._flush()
        self.title = re.sub(r"\s+", " ", self.title).strip()


def is_public_url(url: str) -> bool:
    """Block localhost, private and link-local targets (SSRF guard)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    try:
        infos = socket.getaddrinfo(
            parsed.hostname,
            parsed.port or (443 if parsed.scheme == "https" else 80),
        )
    except (socket.gaierror, OSError):
        return False
    for info in infos:
        ip = ipaddress.ip_address(info[4][0])
        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return False
    return True


class _SafeRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not is_public_url(newurl):
            raise ValueError("Redirect to a non-public URL blocked.")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def fetch_url(url: str, allow_private: bool = False) -> tuple[str, str, bytes]:
    """Fetch a URL with size/time limits. Returns (final_url, content_type, data)."""
    if not allow_private and not is_public_url(url):
        raise ValueError("Only public http/https URLs are allowed.")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    opener = urllib.request.build_opener(
        *([] if allow_private else [_SafeRedirectHandler()])
    )
    with opener.open(request, timeout=FETCH_TIMEOUT) as response:
        final_url = response.geturl()
        content_type = (response.headers.get("Content-Type") or "").lower()
        data = response.read(MAX_PAGE_BYTES + 1)[:MAX_PAGE_BYTES]
    return final_url, content_type, data


_ROBOTS_CACHE: dict[str, urllib.robotparser.RobotFileParser | None] = {}


def robots_allowed(url: str) -> bool:
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    if origin not in _ROBOTS_CACHE:
        parser = urllib.robotparser.RobotFileParser()
        parser.set_url(f"{origin}/robots.txt")
        try:
            parser.read()
        except Exception:
            parser = None
        _ROBOTS_CACHE[origin] = parser
    parser = _ROBOTS_CACHE[origin]
    return True if parser is None else parser.can_fetch(USER_AGENT, url)


def source_label(url: str, title: str) -> str:
    title = re.sub(r"\s+", " ", title).strip()
    if title and len(title) <= 60:
        return title
    parsed = urlparse(url)
    return f"{parsed.netloc}{parsed.path.rstrip('/') or '/'}"[:60]


def _store_chunk(state: "AppState", known: set, chunk: Chunk) -> int:
    key = (chunk.url or chunk.filename, chunk.page, chunk.text)
    if key in known:
        return 0
    state.chunks.append(chunk)
    known.add(key)
    return 1


def discover_sitemap_urls(
    origin: str, prefix: str, allow_private: bool = False
) -> list[str]:
    """Find docs pages under a path using /sitemap.xml (one index level)."""
    found: list[str] = []
    pending = [f"{origin}/sitemap.xml"]
    seen_maps: set[str] = set()

    while pending and len(seen_maps) < 4 and len(found) < MAX_SITEMAP_URLS:
        sitemap_url = pending.pop(0)
        if sitemap_url in seen_maps:
            continue
        seen_maps.add(sitemap_url)
        try:
            _, _ctype, data = fetch_url(sitemap_url, allow_private=allow_private)
            root = ET.fromstring(data.decode("utf-8", errors="replace"))
        except Exception:
            continue
        locs = [
            el.text.strip()
            for el in root.iter()
            if el.tag.endswith("loc") and el.text
        ]
        if root.tag.endswith("sitemapindex"):
            pending.extend(locs[:3])
        else:
            for loc in locs:
                if urlparse(loc).path.startswith(prefix):
                    found.append(loc)
                if len(found) >= MAX_SITEMAP_URLS:
                    break
    return found


def index_urls(
    urls: list[str],
    max_pages: int = MAX_CRAWL_PAGES,
    allow_private: bool = False,
) -> tuple[int, list[str]]:
    """Fetch documentation URLs, crawl their docs scope, and index sections.

    Coverage comes from the seed page, its sitemap and same-scope links.
    Web chunks are smaller than file chunks to keep prompt tokens low.
    """
    state = get_state()
    known = {(c.url or c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []
    queue: list[str] = []
    scopes: list[tuple[str, str, str]] = []  # scheme, netloc, path prefix

    for raw in urls:
        url = raw.strip()
        if not url:
            continue
        if not url.startswith(("http://", "https://")):
            errors.append(f"{url}: only http/https URLs are supported")
            continue
        parsed = urlparse(url)
        segments = [s for s in parsed.path.split("/") if s]
        if parsed.path.endswith("/"):
            prefix = parsed.path
        elif len(segments) >= 2:
            # /3/library/json.html -> /3/ ; /docs/guide/intro -> /docs/
            prefix = f"/{segments[0]}/"
        else:
            prefix = "/"
        scopes.append((parsed.scheme, parsed.netloc, prefix))
        queue.append(url)

    # Sitemaps widen coverage without blindly following every link.
    for scheme, netloc, prefix in scopes:
        for page in discover_sitemap_urls(
            f"{scheme}://{netloc}", prefix, allow_private=allow_private
        ):
            if page not in queue:
                queue.append(page)

    visited: set[str] = set()
    while queue and len(visited) < max_pages:
        url = urldefrag(queue.pop(0))[0]
        if url in visited:
            continue
        visited.add(url)
        if not allow_private and not is_public_url(url):
            errors.append(f"{url}: only public URLs are allowed")
            continue
        if not robots_allowed(url):
            errors.append(f"{url}: blocked by robots.txt")
            continue
        time.sleep(CRAWL_DELAY)  # be polite to the docs server
        try:
            final_url, content_type, data = fetch_url(url, allow_private=allow_private)
        except Exception as exc:
            errors.append(f"{url}: {exc}")
            continue

        suffix = Path(urlparse(final_url).path).suffix.lower()
        is_html = "html" in content_type or (
            not content_type and suffix in ("", ".html", ".htm")
        )

        if is_html:
            charset_match = re.search(r"charset=([\w-]+)", content_type)
            charset = charset_match.group(1) if charset_match else "utf-8"
            parser = DocsHTMLParser()
            parser.feed(data.decode(charset, errors="replace"))
            parser.close()
            label = source_label(final_url, parser.title)

            for section_idx, (heading, body) in enumerate(parser.sections, start=1):
                if len(body.split()) < 5:
                    continue  # skip nav / stub sections
                for chunk in chunk_pages(
                    [(section_idx, f"{heading}\n{body}")],
                    label,
                    size=WEB_CHUNK_WORDS,
                    overlap=WEB_CHUNK_OVERLAP,
                ):
                    chunk.url = final_url
                    chunk.section = heading
                    added += _store_chunk(state, known, chunk)

            if len(visited) < max_pages:
                for href in parser.links:
                    link = urldefrag(urljoin(final_url, href))[0]
                    if link in visited or link in queue:
                        continue
                    parsed_link = urlparse(link)
                    if parsed_link.scheme not in ("http", "https") or parsed_link.query:
                        continue
                    if any(
                        parsed_link.scheme == scheme
                        and parsed_link.netloc == netloc
                        and parsed_link.path.startswith(prefix)
                        for scheme, netloc, prefix in scopes
                    ):
                        queue.append(link)

        elif suffix == ".pdf" or "pdf" in content_type:
            name = urlparse(final_url).path.rsplit("/", 1)[-1] or "document.pdf"
            for page_number, page_text in extract_pages(name, data):
                for chunk in chunk_pages([(page_number, page_text)], name):
                    chunk.url = final_url
                    added += _store_chunk(state, known, chunk)

        elif "text/plain" in content_type or suffix in (".txt", ".md", ".rst", ".text"):
            name = urlparse(final_url).path.rsplit("/", 1)[-1] or final_url
            text = data.decode("utf-8", errors="replace")
            for chunk in chunk_pages([(1, text)], name):
                chunk.url = final_url
                added += _store_chunk(state, known, chunk)

        else:
            errors.append(
                f"{url}: skipped unsupported content type ({content_type or 'unknown'})"
            )

    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------














def get_state() -> AppState:
    if "rag_state" not in st.session_state:
        loaded = load_state()
        if loaded is None:
            st.session_state.rag_state = AppState()
        else:
            loaded_state, theme = loaded
            st.session_state.rag_state = loaded_state
            if "theme" not in st.session_state:
                st.session_state["theme"] = theme
    state = st.session_state.rag_state
    # Repair empty assistant turns persisted by earlier app versions.
    for message in state.messages:
        if message.get("role") == "assistant" and not message.get("content", "").strip():
            message["content"] = FALLBACK_ANSWER
    return state


def get_secret(name: str) -> str | None:
    """Read a Streamlit secret without failing when no secrets file exists."""
    try:
        value = st.secrets.get(name)
    except Exception:
        return None
    return str(value) if value else None


def persist_state() -> None:
    save_state(get_state(), st.session_state.get("theme", "Dark"))


def add_message(state: AppState, message: dict) -> None:
    state.messages.append(message)
    persist_state()


def update_embeddings(api_key: str, base_url: str, model: str) -> int:
    """Embed any newly indexed chunks (enables dense hybrid retrieval)."""
    state = get_state()
    pending = state.chunks[state.embedded_chunks :]
    if not pending:
        return 0
    vectors = embed_texts(api_key, model, [c.text for c in pending], base_url=base_url)
    matrix = np.asarray(vectors, dtype=np.float32)
    state.embeddings = (
        matrix if state.embeddings is None else np.vstack([state.embeddings, matrix])
    )
    state.embedded_chunks = len(state.chunks)
    state.embedding_model = model
    persist_state()
    return len(pending)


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
    state.embeddings = None
    state.embedded_chunks = 0
    state.embedding_model = ""


# ---------------------------------------------------------------------------
# LLM (OpenRouter, OpenAI-compatible)
# ---------------------------------------------------------------------------
























# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------












# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon=":material/description:", layout="wide")
    state = get_state()
    st.session_state.setdefault("theme", "Dark")
    st.markdown(ANIMATION_CSS, unsafe_allow_html=True)
    if st.session_state["theme"] == "Light":
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)

    # ---- Header ----
    st.markdown(
        f'<div class="app-header">{SPARKLE_SVG}<h1 class="app-title">Document Q&A</h1></div>'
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
        if st.button(
            "Index documents",
            type="primary",
            icon=":material/upload_file:",
            disabled=not files,
        ):
            added, errors = add_documents(files)
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} new chunks.")

        if state.metrics.queries:
            with st.expander("Session metrics", expanded=False):
                st.markdown(
                    f'<div class="doc-item"><span>Queries</span>'
                    f'<span class="doc-count">{state.metrics.queries}</span></div>'
                    f'<div class="doc-item"><span>Avg retrieval</span>'
                    f'<span class="doc-count">{state.metrics.avg_ms:.1f} ms</span></div>'
                    f'<div class="doc-item"><span>Errors</span>'
                    f'<span class="doc-count">{state.metrics.errors}</span></div>',
                    unsafe_allow_html=True,
                )

        st.divider()
        st.subheader("Documentation URL")
        url_input = st.text_area(
            "URLs (one per line)",
            placeholder="https://docs.python.org/3/library/json.html",
            height=80,
            label_visibility="collapsed",
        )
        max_pages = st.selectbox(
            "Max pages per URL",
            [10, 25, 50, 100],
            index=1,
            help="Crawls the docs scope discovered from the seed URL, sitemap and links.",
        )
        if st.button(
            "Index URLs",
            icon=":material/link:",
            disabled=not url_input.strip(),
        ):
            with st.spinner("Fetching documentation ..."):
                added, errors = index_urls(
                    url_input.splitlines(), max_pages=max_pages
                )
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} chunks from URLs.")
        st.caption(
            "Uses the docs sitemap and same-scope links, honours robots.txt, "
            "and indexes compact section chunks."
        )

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
        if st.button(
            "Clear documents",
            icon=":material/delete_outline:",
            disabled=not state.chunks,
        ):
            reset_documents()
            persist_state()
            st.rerun()

        st.divider()
        st.subheader("Model")
        provider = st.selectbox("Provider", list(PROVIDERS.keys()))
        preset = PROVIDERS[provider]
        base_url = st.text_input(
            "Base URL",
            value=preset["base_url"],
            key=f"base_url_{provider}",
            help="Any OpenAI-compatible endpoint, cloud or local.",
        )
        model = st.text_input(
            "Model",
            value=preset["model"],
            key=f"model_{provider}",
        )
        api_key_input = st.text_input(
            "API key",
            type="password",
            key=f"api_key_{provider}",
            help=f"Optional if {preset['env']} is set in the environment.",
        )
        embedding_model = st.text_input(
            "Embedding model (optional)",
            value=state.embedding_model,
            key=f"embed_model_{provider}",
            help="Enables hybrid (BM25 + dense) retrieval. Example: text-embedding-3-small.",
        )
        if st.button(
            "Build embeddings",
            icon=":material/scatter_plot:",
            disabled=not (embedding_model.strip() and state.chunks),
        ):
            embed_key = (
                get_api_key(api_key_input, preset["env"])
                or get_secret(preset["env"])
                or ("local" if preset["local"] else None)
            )
            if not embed_key:
                st.error("Missing API key for embeddings.")
            else:
                try:
                    with st.spinner("Embedding chunks ..."):
                        made = update_embeddings(
                            embed_key, base_url, embedding_model.strip()
                        )
                    st.success(
                        f"Embedded {made} chunks." if made else "Embeddings are up to date."
                    )
                except Exception as exc:
                    st.warning(f"Embedding failed; using BM25 only: {exc}")
        st.caption(
            "Works with any OpenAI-compatible API: OpenRouter, OpenAI, Groq, "
            "Together, DeepSeek, Mistral, Ollama, LM Studio, or a custom endpoint."
        )

        st.divider()
        is_light = st.session_state["theme"] == "Light"
        if st.button(
            "Dark mode" if is_light else "Light mode",
            icon=":material/dark_mode:" if is_light else ":material/light_mode:",
        ):
            st.session_state["theme"] = "Dark" if is_light else "Light"
            persist_state()
            st.rerun()

    if not state.chunks:
        st.info("Upload and index documents in the sidebar, then ask a question below.")
        return

    assert state.index is not None

    # Reserve the empty-state slot now, but fill it only after we know this
    # run has no submitted question (typed, retried, or suggested).
    empty_placeholder = st.empty()
    pending_question = st.session_state.pop("pending_question", None)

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

            if sources:
                render_sources_panel(
                    sources,
                    expanded=sources_expanded,
                    key_prefix=f"hist_{idx}",
                )
            # Actions only on the most recent, non-empty assistant answer
            if (
                role == "assistant"
                and idx == len(state.messages) - 1
                and raw_content.strip()
                and not message.get("is_error")
            ):
                render_message_actions(raw_content, f"hist_{idx}")

            # Timestamp belongs to its own message, at the bottom.
            if ts:
                ts_class = "ts-caption user-ts" if role == "user" else "ts-caption"
                st.markdown(
                    f'<div class="{ts_class}">{ts}</div>',
                    unsafe_allow_html=True,
                )

    # ---- New query ----
    question = st.chat_input("Ask anything about your documents...")
    if not question:
        question = pending_question

    if not question:
        if not state.messages:
            with empty_placeholder.container():
                st.markdown(
                    '<div class="empty-state">What would you like to know?</div>',
                    unsafe_allow_html=True,
                )
                suggestions = (
                    "Summarize the documents",
                    "What are the key topics?",
                    "How many pages are indexed?",
                )
                for suggestion in suggestions:
                    if st.button(suggestion, key=f"suggest_{suggestion}"):
                        st.session_state["pending_question"] = suggestion
                        st.rerun()
        return

    # Append user message and render it once
    add_message(state, 
        {"role": "user", "content": question, "ts": datetime.now().strftime("%H:%M")}
    )
    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-bubble">{html.escape(question)}</div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="ts-caption user-ts">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )

    api_key = get_api_key(api_key_input, preset["env"]) or get_secret(preset["env"])
    # Local providers (Ollama, LM Studio) accept any non-empty key.
    effective_key = api_key or ("local" if preset["local"] else None)
    has_key = effective_key is not None
    embed_model = (embedding_model or "").strip() or state.embedding_model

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
            # ---- Step 1: query rewrite (skipped when already self-contained) ----
            planned = plan_query(question, state.messages[:-1], state.index)
            if planned is not None:
                rewrite = planned
                set_activity("Query ready", f"intent: {rewrite['intent']} · no rewrite needed")
            else:
                set_activity("Rewriting query", "resolving pronouns & typos")
                rewrite = rewrite_question(
                    question, state.messages[:-1], effective_key, model, base_url
                )
            standalone_query = rewrite["standalone_query"]
            intent = rewrite["intent"]
            query_variants = rewrite["query_variants"]

            # ---- Step 2: retrieve / route by intent ----
            set_activity("Searching chunks", f"intent: {intent}")
            t0 = time.time()
            messages: list[dict] | None = None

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
                # Optional dense half of hybrid retrieval.
                if (
                    state.embeddings is not None
                    and len(state.embeddings) == len(state.chunks)
                    and embed_model
                    and has_key
                ):
                    try:
                        query_vector = np.asarray(
                            embed_texts(
                                effective_key,
                                embed_model,
                                [standalone_query],
                                base_url=base_url,
                            )[0],
                            dtype=np.float32,
                        )
                        dense = dense_ranking(
                            query_vector, state.embeddings, state.chunks
                        )
                        if dense:
                            fused = fuse_rankings(
                                [[c for c, _ in fused], dense]
                            )
                    except Exception:
                        pass
                retrieved = rerank(standalone_query, fused)
                latency_ms = (time.time() - t0) * 1000

                if not has_key:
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
            elif not has_key:
                error = MISSING_KEY_ERROR
            else:
                first_token = True
                llm_messages = messages or build_messages(
                    question, results_for_llm, state.chunks
                )
                for token in stream_answer(effective_key, model, llm_messages, base_url):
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

        state.metrics.record(latency_ms, len(results_ui), error=bool(error))
        get_logger().info(
            "query intent=%s retrieved=%d latency_ms=%.1f error=%s",
            intent,
            len(results_ui),
            latency_ms,
            error or "none",
        )

        # ---- Error handling ----
        if error:
            if error == MISSING_KEY_ERROR:
                st.warning(error)
                note = f"_{error} Retrieved sources are shown below._"
            else:
                st.warning(f"OpenRouter request failed: {error}")
                note = f"_The API request failed ({error}). Retrieved sources are shown below._"
            if results_ui:
                render_sources_panel(results_ui, expanded=True, key_prefix="error")
            add_message(state, 
                {
                    "role": "assistant",
                    "content": note,
                    "sources": results_ui,
                    "sources_expanded": True,
                    "is_error": True,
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
            render_sources_panel(
                results_ui,
                expanded=sources_expanded,
                key_prefix="live",
            )

        # When LLM refused to answer but chunks were retrieved, show a note
        # with the retrieved chunk count so users know what was found.
        if results_ui and answer.strip() == FALLBACK_ANSWER:
            st.info(
                f"Retrieved {len(results_ui)} relevant chunk(s) from your documents, "
                "but the model couldn't synthesize an answer from them. "
                "Expand Sources below to see the retrieved passages."
            )

        # ---- Persist assistant message (raw text; citations formatted on render) ----
        add_message(state, 
            {
                "role": "assistant",
                "content": answer,
                "sources": results_ui,
                "sources_expanded": sources_expanded,
                "ts": datetime.now().strftime("%H:%M"),
            }
        )
        render_message_actions(answer, "live")
        st.markdown(
            f'<div class="ts-caption">{datetime.now().strftime("%H:%M")}</div>',
            unsafe_allow_html=True,
        )


if __name__ == "__main__":
    main()
