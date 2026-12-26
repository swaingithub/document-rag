"""Lightweight Document Q&A (RAG) app — modern dark theme, live streaming, zero model downloads.

Stack:
- Streamlit           UI
- NumPy BM25          local retrieval (no GPU, no torch, no model downloads)
- OpenRouter          free LLM for grounded answer generation + query rewriting

Run:  streamlit run app.py
"""

from __future__ import annotations

import csv
import html
import io
import ipaddress
import os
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
from openpyxl import load_workbook
from pypdf import PdfReader

from auth import authenticate, can, load_users
from drive import CREDENTIALS_ENV_VAR, DEFAULT_CREDENTIALS_PATH, build_service, fetch_file, iter_folder_files
from sharepoint import ENV_CLIENT_ID, ENV_CLIENT_SECRET, ENV_TENANT_ID
from sharepoint import build_client as build_sharepoint_client
from sharepoint import fetch_file as fetch_sharepoint_file
from sharepoint import iter_folder_files as iter_sharepoint_files
from sharepoint import resolve_folder as resolve_sharepoint_folder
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
from storage import (
    STORE_PATH,
    AppState,
    generate_workspace_token,
    load_state,
    load_state_if_changed,
    normalize_workspace_token,
    save_state,
    store_mtime,
    token_store_path,
    store_changed,
)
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
# Spreadsheet cells per extracted page; keeps a page near one 350-word chunk
# while the header row is repeated on every page for context.
SPREADSHEET_MAX_CELLS_PER_PAGE = 150


def _cell_text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, (str, int, float, bool)):
        text = str(value)
    elif hasattr(value, "isoformat"):  # date / datetime / time cells
        text = value.isoformat()
    else:
        text = str(value)
    return re.sub(r"\s+", " ", text).strip()


def _unique_headers(raw_header: list[str]) -> list[str]:
    headers: list[str] = []
    seen: dict[str, int] = {}
    for index, raw in enumerate(raw_header, start=1):
        name = raw.strip() or f"Column{index}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        headers.append(name)
    return headers


def _table_to_pages(
    rows, label: str, start_page: int = 1
) -> tuple[list[tuple[int, str]], int]:
    """Turn spreadsheet rows into header-labelled text pages.

    The first non-empty row is the header. Each page repeats the headers and
    renders rows as ``Row 2: Name=Alice | Amount=500`` so a value stays tied
    to its column (and sheet/row) in retrieval and in the LLM context.
    Page numbers are sequential from ``start_page`` and unique per file.
    """
    numbered = [
        (number, [_cell_text(cell) for cell in row])
        for number, row in enumerate(rows, start=1)
    ]
    while numbered and not any(numbered[0][1]):
        numbered.pop(0)
    if not numbered:
        return [], start_page

    width = max(len(row) for _, row in numbered)
    headers = _unique_headers(numbered[0][1] + [""] * (width - len(numbered[0][1])))
    data_rows = [(number, row) for number, row in numbered[1:] if any(row)]
    pages: list[tuple[int, str]] = []
    if not data_rows:
        return pages, start_page

    rows_per_page = max(1, min(50, SPREADSHEET_MAX_CELLS_PER_PAGE // max(1, width)))
    for start in range(0, len(data_rows), rows_per_page):
        block = data_rows[start : start + rows_per_page]
        lines = [
            f"{label} | Rows {block[0][0]}-{block[-1][0]}",
            "Columns: " + " | ".join(headers),
        ]
        for row_number, row in block:
            padded = row + [""] * (width - len(row))
            lines.append(
                f"Row {row_number}: "
                + " | ".join(f"{header}={value}" for header, value in zip(headers, padded))
            )
        pages.append((start_page + len(pages), "\n".join(lines)))
    return pages, start_page + len(pages)


OCR_INSTALL_HINT = "install the optional OCR deps: pip install -r requirements-ocr.txt"
OCR_MIN_TEXT_CHARS = 20  # pages below this are treated as scanned (no real text layer)
_OCR_ENGINE = None


def _ocr_available() -> bool:
    try:
        import pymupdf  # noqa: F401
        import rapidocr_onnxruntime  # noqa: F401
    except ImportError:
        return False
    return True


def _run_ocr(image_bytes: bytes) -> str:
    global _OCR_ENGINE
    if _OCR_ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR

        _OCR_ENGINE = RapidOCR()
    result, _elapsed = _OCR_ENGINE(image_bytes)
    if not result:
        return ""
    ordered = sorted(
        result,
        key=lambda item: (
            min(point[1] for point in item[0]),
            min(point[0] for point in item[0]),
        ),
    )
    return "\n".join(
        text for item in ordered if (text := str(item[1]).strip())
    )


def _pdf_pages_with_ocr(
    data: bytes, pages: list[tuple[int, str]]
) -> list[tuple[int, str]]:
    """OCR pages whose text layer is missing (scanned pages/images)."""
    needing = {number for number, text in pages if len(text.strip()) < OCR_MIN_TEXT_CHARS}
    if not needing:
        return pages
    placeholder = (
        "[Scanned page with no extractable text. "
        f"To OCR it: {OCR_INSTALL_HINT}]"
    )
    if not _ocr_available():
        if len(needing) == len(pages):
            raise ValueError(
                "This PDF has no extractable text (scanned/images) and OCR is not "
                f"installed - {OCR_INSTALL_HINT}."
            )
        return [
            (number, placeholder if number in needing else text)
            for number, text in pages
        ]
    try:
        import pymupdf

        doc = pymupdf.open(stream=data, filetype="pdf")
        try:
            ocr_text: dict[int, str] = {}
            for page_number in sorted(needing):
                pixmap = doc[page_number - 1].get_pixmap(dpi=200)
                ocr_text[page_number] = _run_ocr(pixmap.tobytes("png"))
        finally:
            doc.close()
    except Exception as exc:
        if len(needing) == len(pages):
            raise ValueError(f"OCR failed for this scanned PDF: {exc}") from exc
        return [
            (number, placeholder if number in needing else text)
            for number, text in pages
        ]
    return [
        (number, ocr_text.get(number) or text)
        for number, text in pages
    ]


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs for PDF/DOCX/TXT/spreadsheet/image files."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [
            (page_number, page.extract_text() or "")
            for page_number, page in enumerate(reader.pages, start=1)
        ]
        return _pdf_pages_with_ocr(data, pages)

    if suffix in (".png", ".jpg", ".jpeg", ".webp"):
        if not _ocr_available():
            raise ValueError(
                f"Image OCR is not installed - {OCR_INSTALL_HINT}."
            )
        try:
            return [(1, _run_ocr(data))]
        except Exception as exc:
            raise ValueError(f"OCR failed for this image: {exc}") from exc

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

    if suffix in (".csv", ".tsv"):
        text = data.decode("utf-8-sig", errors="replace")
        if suffix == ".tsv":
            delimiter = "\t"
        else:
            sample = next((line for line in text.splitlines() if line.strip()), "")
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
        rows = csv.reader(io.StringIO(text), delimiter=delimiter)
        pages, _ = _table_to_pages(rows, label=Path(filename).stem or "Table")
        return pages or [(1, "")]

    if suffix == ".xlsx":
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
        try:
            pages: list[tuple[int, str]] = []
            page_number = 1
            for sheet in workbook.worksheets:
                if sheet.sheet_state != "visible":
                    continue
                sheet_pages, page_number = _table_to_pages(
                    sheet.iter_rows(values_only=True),
                    label=f"Sheet: {sheet.title}",
                    start_page=page_number,
                )
                pages.extend(sheet_pages)
            return pages or [(1, "")]
        finally:
            workbook.close()

    if suffix == ".xls":
        raise ValueError("Unsupported file type: .xls (save the workbook as .xlsx first)")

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


def sync_drive_folder(folder_id: str) -> tuple[int, list[str]]:
    """Index every supported file under a Google Drive folder (deduplicated)."""
    state = get_state()
    known = {(c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []
    try:
        service = build_service()
        entries = list(iter_folder_files(service, folder_id.strip()))
    except Exception as exc:
        return 0, [f"Google Drive: {exc}"]
    for entry in entries:
        label = str(entry.get("name") or entry.get("id") or "file")
        try:
            name, data = fetch_file(service, entry)
            pages = extract_pages(name, data)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        for chunk in chunk_pages(pages, name):
            key = (chunk.filename, chunk.page, chunk.text)
            if key not in known:
                state.chunks.append(chunk)
                known.add(key)
                added += 1
    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


def sync_sharepoint_folder(folder_url: str) -> tuple[int, list[str]]:
    """Index every supported file under a SharePoint folder (deduplicated)."""
    state = get_state()
    known = {(c.filename, c.page, c.text) for c in state.chunks}
    added = 0
    errors: list[str] = []
    try:
        client = build_sharepoint_client(
            os.environ.get(ENV_TENANT_ID) or get_secret(ENV_TENANT_ID) or "",
            os.environ.get(ENV_CLIENT_ID) or get_secret(ENV_CLIENT_ID) or "",
            os.environ.get(ENV_CLIENT_SECRET) or get_secret(ENV_CLIENT_SECRET) or "",
        )
        drive_id, folder_item_id = resolve_sharepoint_folder(client, folder_url)
        entries = list(iter_sharepoint_files(client, drive_id, folder_item_id))
    except Exception as exc:
        return 0, [f"SharePoint: {exc}"]
    for entry in entries:
        label = str(entry.get("name") or entry.get("id") or "file")
        try:
            name, data = fetch_sharepoint_file(client, entry)
            pages = extract_pages(name, data)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        for chunk in chunk_pages(pages, name):
            key = (chunk.filename, chunk.page, chunk.text)
            if key not in known:
                state.chunks.append(chunk)
                known.add(key)
                added += 1
    if added:
        state.index = BM25Index.build(state.chunks)
    return added, errors


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------














def _current_store_path() -> Path:
    """Store file for this session's workspace (token workspace or default)."""
    stored = st.session_state.get("workspace_path")
    if stored:
        return Path(stored)
    token = st.session_state.get("workspace_token")
    return token_store_path(token) if token else STORE_PATH


def get_state() -> AppState:
    if "rag_state" not in st.session_state:
        path = _current_store_path()
        loaded = load_state(path)
        if loaded is None:
            st.session_state.rag_state = AppState()
        else:
            loaded_state, theme = loaded
            st.session_state.rag_state = loaded_state
            if "theme" not in st.session_state:
                st.session_state["theme"] = theme
        st.session_state["rag_store_mtime"] = store_mtime(path)
    state = st.session_state.rag_state
    # Repair empty assistant turns persisted by earlier app versions.
    for message in state.messages:
        if message.get("role") == "assistant" and not message.get("content", "").strip():
            message["content"] = FALLBACK_ANSWER
    return state


def refresh_state_from_store() -> AppState:
    """Adopt changes saved by other visitors on this one server.

    Called once at the start of each run (never mid-operation, so a
    reload cannot discard the current run's own edits).
    """
    if "rag_state" not in st.session_state:
        return get_state()
    changed = load_state_if_changed(
        path=_current_store_path(),
        known_mtime=st.session_state.get("rag_store_mtime"),
    )
    if changed is None:
        return get_state()
    loaded_state, _theme, current_mtime = changed
    loaded_state.metrics = st.session_state.rag_state.metrics
    st.session_state.rag_state = loaded_state
    st.session_state["rag_store_mtime"] = current_mtime
    file_count = len({chunk.filename for chunk in loaded_state.chunks})
    st.session_state["_sync_notice"] = (
        f"Synced from another window/device: {len(loaded_state.chunks)} "
        f"chunks across {file_count} file(s)."
    )
    return get_state()


@st.fragment(run_every=3)
def _live_sync_watcher() -> None:
    """Rerun the whole app when another session saves to the shared store."""
    if store_changed(_current_store_path(), st.session_state.get("rag_store_mtime")):
        st.rerun(scope="app")


def get_secret(name: str) -> str | None:
    """Read a Streamlit secret without failing when no secrets file exists."""
    try:
        value = st.secrets.get(name)
    except Exception:
        return None
    return str(value) if value else None


def persist_state() -> None:
    path = _current_store_path()
    save_state(get_state(), st.session_state.get("theme", "Dark"), path=path)
    st.session_state["rag_store_mtime"] = store_mtime(path)


def add_message(state: AppState, message: dict) -> None:
    state.messages.append(message)
    persist_state()


def update_embeddings(
    api_key: str, base_url: str, model: str, *, deny_training: bool = True,
    provider: str = "",
) -> int:
    """Embed any newly indexed chunks (enables dense hybrid retrieval)."""
    state = get_state()
    pending = state.chunks[state.embedded_chunks :]
    if not pending:
        return 0
    vectors = embed_texts(
        api_key, model, [c.text for c in pending], base_url=base_url,
        deny_training=deny_training, provider=provider,
    )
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
def _current_role() -> str | None:
    user = st.session_state.get("auth_user")
    return user["role"] if user else None


def _render_login(users) -> None:
    st.header("Sign in")
    st.caption("This workspace requires login. Ask an admin for an account.")
    with st.form("login_form"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Sign in", type="primary")
    if submitted:
        user = authenticate(users, username, password)
        if user is None:
            st.error("Invalid username or password.")
        else:
            st.session_state["auth_user"] = {
                "username": user.username,
                "role": user.role,
            }
            st.rerun()


def _format_token(token: str) -> str:
    return "-".join(token[i : i + 5] for i in range(0, len(token), 5))


def _join_workspace(token: str) -> None:
    path = token_store_path(token)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.session_state["workspace_token"] = token
    st.session_state["workspace_path"] = str(path)
    st.session_state.pop("rag_state", None)
    st.session_state.pop("rag_store_mtime", None)
    st.rerun()


def _render_token_gate() -> None:
    st.header("Workspace token")
    st.caption(
        "No account needed: generate a token to create a workspace, or enter "
        "an existing one. Devices using the same token share the same "
        "documents and sync with each other. Treat the token like a "
        "password — anyone who has it can access and change this workspace."
    )
    with st.form("token_form"):
        entered = st.text_input(
            "Workspace token",
            type="password",
            help="Dashes and spaces are ignored.",
        )
        join_clicked = st.form_submit_button("Join workspace", type="primary")
        generate_clicked = st.form_submit_button("Generate a new token")
    if generate_clicked:
        _join_workspace(generate_workspace_token())
    elif join_clicked:
        try:
            _join_workspace(normalize_workspace_token(entered))
        except ValueError as exc:
            st.error(str(exc))


def main() -> None:
    st.set_page_config(page_title="Document Q&A", page_icon=":material/description:", layout="wide")
    try:
        users = load_users()
    except ValueError as exc:
        st.error(f"Login is misconfigured: {exc}")
        return
    if users and not st.session_state.get("auth_user"):
        _render_login(users)
        return
    if not users and not st.session_state.get("workspace_token"):
        _render_token_gate()
        return
    role = _current_role()
    state = refresh_state_from_store()
    _live_sync_watcher()
    st.session_state.setdefault("theme", "Dark")
    st.markdown(ANIMATION_CSS, unsafe_allow_html=True)
    if st.session_state["theme"] == "Light":
        st.markdown(LIGHT_CSS, unsafe_allow_html=True)

    # ---- Header ----
    st.markdown(
        f'<div class="app-header">{SPARKLE_SVG}<h1 class="app-title">Document Q&A</h1></div>'
        '<p class="app-subtitle">Ask questions across your PDF, DOCX, TXT, spreadsheet and scanned/image files. '
        'Retrieval runs locally with BM25; answers are written by a free OpenRouter model.</p>',
        unsafe_allow_html=True,
    )

    with st.sidebar:
        auth_user = st.session_state.get("auth_user")
        if auth_user:
            st.caption(
                f"Signed in as **{html.escape(auth_user['username'])}** "
                f"({html.escape(auth_user['role'])})"
            )
            if st.button("Sign out", icon=":material/logout:"):
                del st.session_state["auth_user"]
                st.rerun()
        workspace_token = st.session_state.get("workspace_token")
        if workspace_token and not users:
            st.subheader("Workspace")
            st.caption(
                "Enter this same token on any device to sync the same "
                "documents. Anyone with the token has full access to this "
                "workspace."
            )
            st.code(_format_token(workspace_token))
            if st.button("Leave workspace", icon=":material/exit_to_app:"):
                st.session_state.pop("workspace_token", None)
                st.session_state.pop("workspace_path", None)
                st.session_state.pop("rag_state", None)
                st.session_state.pop("rag_store_mtime", None)
                st.rerun()
        st.header("Documents")
        if not users:
            st.caption(
                "Shared workspace via token — no account or sign-in needed."
            )
        if users and not can(role, "index"):
            st.caption(
                "View-only role: you can ask questions, but cannot index "
                "documents, build embeddings, or clear the workspace."
            )
        if st.button("Refresh shared workspace", icon=":material/refresh:"):
            st.rerun()
        files = st.file_uploader(
            "Upload documents",
            type=["pdf", "docx", "txt", "csv", "tsv", "xlsx", "png", "jpg", "jpeg", "webp"],
            accept_multiple_files=True,
            help="Spreadsheets (CSV/TSV/XLSX) are indexed row by row, sheet by sheet. "
            "Scanned PDFs and images are OCR'd when the optional deps are installed "
            "(requirements-ocr.txt).",
        )
        if st.button(
            "Index documents",
            type="primary",
            icon=":material/upload_file:",
            disabled=not files or not can(role, "index"),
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
            disabled=not url_input.strip() or not can(role, "index"),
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

        st.divider()
        st.subheader("Google Drive folder")
        drive_folder_id = st.text_input(
            "Drive folder ID",
            placeholder="1AbC... folder id from the Drive URL",
            help="Share the folder (read-only) with your service account email, "
            "save its key at .streamlit/drive-credentials.json (or set "
            "GOOGLE_SERVICE_ACCOUNT_FILE), then sync. Subfolders are included; "
            "Google Docs/Sheets/Slides export to TXT/CSV/PDF.",
        )
        drive_configured = (
            Path(os.environ.get(CREDENTIALS_ENV_VAR) or DEFAULT_CREDENTIALS_PATH).exists()
        )
        if not drive_configured:
            st.caption(
                "Not set up yet: add the service-account key at "
                ".streamlit/drive-credentials.json (or set "
                f"{CREDENTIALS_ENV_VAR}) before syncing."
            )
        if st.button(
            "Sync Drive folder",
            icon=":material/folder_open:",
            disabled=not drive_folder_id.strip() or not can(role, "index") or not drive_configured,
        ):
            with st.spinner("Syncing Drive folder ..."):
                added, errors = sync_drive_folder(drive_folder_id)
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} new chunks from Drive.")

        st.divider()
        st.subheader("SharePoint folder")
        sharepoint_url = st.text_input(
            "SharePoint folder URL",
            placeholder="https://contoso.sharepoint.com/sites/team/Shared Documents/Reports",
            help="Paste the folder URL from the SharePoint library address bar. "
            "Requires an Azure AD app with Microsoft Graph Sites.Read.All "
            "(admin consent) and SHAREPOINT_TENANT_ID / SHAREPOINT_CLIENT_ID / "
            "SHAREPOINT_CLIENT_SECRET set in the environment or secrets.",
        )
        sharepoint_configured = all(
            os.environ.get(name) or get_secret(name)
            for name in (ENV_TENANT_ID, ENV_CLIENT_ID, ENV_CLIENT_SECRET)
        )
        if not sharepoint_configured:
            st.caption(
                "Not set up yet: set SHAREPOINT_TENANT_ID / "
                "SHAREPOINT_CLIENT_ID / SHAREPOINT_CLIENT_SECRET in the "
                "environment or Streamlit secrets before syncing."
            )
        if st.button(
            "Sync SharePoint folder",
            icon=":material/folder_shared:",
            disabled=not sharepoint_url.strip() or not can(role, "index") or not sharepoint_configured,
        ):
            with st.spinner("Syncing SharePoint folder ..."):
                added, errors = sync_sharepoint_folder(sharepoint_url)
            for error in errors:
                st.error(error)
            if added:
                persist_state()
                st.success(f"Indexed {added} new chunks from SharePoint.")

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
            disabled=not state.chunks or not can(role, "clear"),
        ):
            reset_documents()
            persist_state()
            st.rerun()

        st.divider()
        st.subheader("Model")
        provider = st.selectbox("Provider", list(PROVIDERS.keys()))
        preset = PROVIDERS[provider]
        if preset.get("langchain"):
            base_url = preset["base_url"]
            st.caption(
                "Connects via LangChain (no base URL needed). If this "
                "provider fails, install the optional extras: "
                "`pip install -r requirements.txt`."
            )
        else:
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
        privacy_deny = st.checkbox(
            "Block training (OpenRouter)",
            value=True,
            help="Ask OpenRouter not to route to providers that train on "
            "prompts (data_collection=deny). Some models may become "
            "unavailable. Ignored by non-OpenRouter and local providers. "
            "Obvious secrets in documents are always redacted before sending.",
        )
        _model_name = model.strip().lower()
        if _model_name.endswith(":free") or _model_name == "openrouter/free":
            st.warning(
                "Free model: the hosting provider may log or train on the "
                "document chunks sent to it. For private documents use a "
                "local model (Ollama/LM Studio) or a no-training endpoint."
            )
        api_key_input = st.text_input(
            "API key",
            type="password",
            key=f"api_key_{provider}",
            help=f"Optional if {preset['env']} is set in the environment.",
        )
        if preset.get("langchain") == "google":
            st.caption(
                "Use a Google AI Studio key for Gemini "
                "(aistudio.google.com/apikey) — OpenRouter/Anthropic keys "
                "will be rejected. Clear any autofilled key first."
            )
        elif preset.get("langchain") == "anthropic":
            st.caption(
                "Use an Anthropic API key for Claude "
                "(console.anthropic.com) — OpenRouter/Google keys will be rejected."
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
            disabled=not (embedding_model.strip() and state.chunks) or not can(role, "embed"),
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
                            embed_key, base_url, embedding_model.strip(),
                            deny_training=privacy_deny, provider=provider,
                        )
                    st.success(
                        f"Embedded {made} chunks." if made else "Embeddings are up to date."
                    )
                except Exception as exc:
                    st.warning(f"Embedding failed; using BM25 only: {exc}")
        st.caption(
            "Works with any OpenAI-compatible API (OpenRouter, OpenAI, Groq, "
            "Together, DeepSeek, Mistral, xAI, Fireworks, Cerebras, Ollama, "
            "LM Studio, custom) plus Anthropic and Google Gemini via LangChain."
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

    # ---- KPI strip (after the sidebar, so counts reflect indexing done
    # by a button click earlier in this same run) ----
    render_kpi_strip(state)
    sync_notice = st.session_state.pop("_sync_notice", None)
    if sync_notice:
        st.success(sync_notice)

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
        rewrite_ms = 0.0
        generation_ms = 0.0
        ttft_ms = 0.0

        try:
            # ---- Step 1: query rewrite (skipped when already self-contained) ----
            planned = plan_query(question, state.messages[:-1], state.index)
            if planned is not None:
                rewrite = planned
                set_activity("Query ready", f"intent: {rewrite['intent']} · no rewrite needed")
            else:
                set_activity("Rewriting query", "resolving pronouns & typos")
                rewrite_t0 = time.time()
                rewrite = rewrite_question(
                    question, state.messages[:-1], effective_key, model, base_url,
                    deny_training=privacy_deny, provider=provider,
                )
                rewrite_ms = (time.time() - rewrite_t0) * 1000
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
                                deny_training=privacy_deny,
                                provider=provider,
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
                gen_t0 = time.time()
                last_render = 0.0
                for token in stream_answer(
                    effective_key, model, llm_messages, base_url,
                    deny_training=privacy_deny, provider=provider,
                ):
                    if first_token:
                        # The streaming text is the indicator now.
                        ttft_ms = (time.time() - gen_t0) * 1000
                        activity_placeholder.empty()
                        first_token = False
                    full_answer += token
                    # Throttle UI renders to ~10/sec: re-rendering markdown
                    # on every token makes long answers progressively slower.
                    now = time.monotonic()
                    if now - last_render >= 0.1:
                        last_render = now
                        answer_placeholder.markdown(
                            format_citations(full_answer)
                            + '<span class="stream-caret"></span>',
                            unsafe_allow_html=True,
                        )
                generation_ms = (time.time() - gen_t0) * 1000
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
            "query user=%s provider=%s model=%s intent=%s retrieved=%d latency_ms=%.1f "
            "rewrite_ms=%.1f ttft_ms=%.1f generation_ms=%.1f error=%s",
            (st.session_state.get("auth_user") or {}).get("username", "local"),
            provider,
            model,
            intent,
            len(results_ui),
            latency_ms,
            rewrite_ms,
            ttft_ms,
            generation_ms,
            error or "none",
        )

        # ---- Error handling ----
        if error:
            if error == MISSING_KEY_ERROR:
                st.warning(error)
                note = f"_{error} Retrieved sources are shown below._"
            else:
                st.warning(f"{provider} request failed: {error}")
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
