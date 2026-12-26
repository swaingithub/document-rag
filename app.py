"""DocuAsk: lightweight document Q&A (RAG) app — modern dark theme, live streaming, zero model downloads.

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
import secrets
import socket
import time
import urllib.request
import urllib.robotparser
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from html.parser import HTMLParser
from pathlib import Path
from datetime import datetime
from urllib.parse import urldefrag, urljoin, urlparse

import numpy as np
import streamlit as st
from docx import Document
from openpyxl import load_workbook
from pypdf import PdfReader

from auth import GUEST, TooManyAttempts, can, load_users, login_required, sign_in
from drive import CREDENTIALS_ENV_VAR, DEFAULT_CREDENTIALS_PATH, build_service, fetch_file, iter_folder_files
from sharepoint import ENV_CLIENT_ID, ENV_CLIENT_SECRET, ENV_TENANT_ID
from sharepoint import build_client as build_sharepoint_client
from sharepoint import fetch_file as fetch_sharepoint_file
from sharepoint import iter_folder_files as iter_sharepoint_files
from sharepoint import resolve_folder as resolve_sharepoint_folder
from llm import (
    MISSING_KEY_ERROR,
    PROVIDERS,
    QUERY_EMBED_TIMEOUT,
    build_messages,
    check_base_url,
    check_connection,
    embed_texts,
    explain_error,
    generate_answer,
    plan_query,
    resolve_api_key,
    rewrite_question,
    run_with_deadline,
    server_key_allowed,
    warm_up,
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
    delete_chat,
    generate_workspace_token,
    list_chats,
    load_state,
    load_state_if_changed,
    normalize_workspace_token,
    only_files,
    open_chat,
    remove_file,
    save_state,
    start_chat,
    store_lock,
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
    apply_theme,
    render_brand,
    render_copy_button,
    render_sources_panel,
    render_top_bar,
    render_welcome,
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


def _add_new_passages(found: list[Chunk]) -> int:
    """Save the passages the workspace doesn't have yet; returns how many."""
    if not found:
        return 0
    added = 0
    with editing() as state:
        known = {(c.url or c.filename, c.page, c.text) for c in state.chunks}
        for chunk in found:
            key = (chunk.url or chunk.filename, chunk.page, chunk.text)
            if key not in known:
                state.chunks.append(chunk)
                known.add(key)
                added += 1
        if added:
            state.index = BM25Index.build(state.chunks)
    return added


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
    found: list[Chunk] = []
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
                    found.append(chunk)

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
                    found.append(chunk)

        elif "text/plain" in content_type or suffix in (".txt", ".md", ".rst", ".text"):
            name = urlparse(final_url).path.rsplit("/", 1)[-1] or final_url
            text = data.decode("utf-8", errors="replace")
            for chunk in chunk_pages([(1, text)], name):
                chunk.url = final_url
                found.append(chunk)

        else:
            errors.append(
                f"{url}: skipped unsupported content type ({content_type or 'unknown'})"
            )

    return _add_new_passages(found), errors


def sync_drive_folder(folder_id: str) -> tuple[int, list[str]]:
    """Index every supported file under a Google Drive folder (deduplicated)."""
    found: list[Chunk] = []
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
        found.extend(chunk_pages(pages, name))
    return _add_new_passages(found), errors


def sync_sharepoint_folder(folder_url: str) -> tuple[int, list[str]]:
    """Index every supported file under a SharePoint folder (deduplicated)."""
    found: list[Chunk] = []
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
        found.extend(chunk_pages(pages, name))
    return _add_new_passages(found), errors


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


def _keep_open_chat(state: AppState) -> None:
    """Show the chat this browser had open; a new visitor starts in an empty one."""
    chat_id = st.session_state.setdefault("chat_id", secrets.token_hex(4))
    if not open_chat(state, chat_id):
        start_chat(state, chat_id)


def get_state() -> AppState:
    if "rag_state" not in st.session_state:
        path = _current_store_path()
        # Read first: a save landing during the load is then noticed later.
        st.session_state["rag_store_mtime"] = store_mtime(path)
        loaded = load_state(path)
        if loaded is None:
            state = AppState()
        else:
            state, theme = loaded
            if "theme" not in st.session_state:
                st.session_state["theme"] = theme
        _keep_open_chat(state)
        st.session_state["rag_state"] = state
    state = st.session_state["rag_state"]
    # Repair empty assistant turns persisted by earlier app versions.
    for message in state.messages:
        if message.get("role") == "assistant" and not message.get("content", "").strip():
            message["content"] = FALLBACK_ANSWER
    return state


def _adopt_saved_changes() -> AppState:
    """Load what other visitors saved, if anything. Call with the store locked."""
    if "rag_state" not in st.session_state:
        return get_state()
    changed = load_state_if_changed(
        path=_current_store_path(),
        known_mtime=st.session_state.get("rag_store_mtime"),
    )
    if changed is None:
        return get_state()
    loaded_state, _theme, current_mtime = changed
    loaded_state.metrics = st.session_state["rag_state"].metrics
    _keep_open_chat(loaded_state)
    st.session_state["rag_state"] = loaded_state
    st.session_state["rag_store_mtime"] = current_mtime
    file_count = len({chunk.filename for chunk in loaded_state.chunks})
    st.session_state["_sync_notice"] = (
        f"Synced from another window/device: {len(loaded_state.chunks)} "
        f"chunks across {file_count} file(s)."
    )
    return get_state()


def refresh_state_from_store() -> AppState:
    """The workspace as last saved by anyone on this server."""
    path = _current_store_path()
    if "rag_state" in st.session_state and not store_changed(
        path, st.session_state.get("rag_store_mtime")
    ):
        return get_state()
    with store_lock(path):
        return _adopt_saved_changes()


@contextmanager
def editing():
    """The only way to change a workspace: ``with editing() as state: ...``.

    Changes are made to the latest saved version and saved before anyone else
    can change it, so people sharing a workspace never undo each other's work.
    Do slow work (reading files, calling a model) before entering.
    """
    with store_lock(_current_store_path()):
        state = _adopt_saved_changes()
        try:
            yield state
            _persist_state()
        except BaseException:
            # Not saved, so forget it: the next read loads the saved version.
            st.session_state.pop("rag_state", None)
            raise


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


def _persist_state() -> None:
    path = _current_store_path()
    save_state(get_state(), st.session_state.get("theme", "Dark"), path=path)
    st.session_state["rag_store_mtime"] = store_mtime(path)


def add_message(message: dict, answers: dict | None = None) -> None:
    """Save a message to the open chat.

    An answer goes right after the question it ``answers``: someone else may
    have asked another one in the same chat meanwhile.
    """
    with editing() as state:
        spot = len(state.messages)
        if answers is not None:
            waiting = [
                i for i, m in enumerate(state.messages, start=1)
                if all(m.get(k) == answers[k] for k in ("role", "content", "ts"))
                and (i == len(state.messages) or state.messages[i]["role"] == "user")
            ]
            if not waiting:
                return  # the chat was deleted while the answer was being written
            spot = waiting[-1]
        state.messages.insert(spot, message)
        state.chat_updated = datetime.now().isoformat(timespec="seconds")


def update_embeddings(
    api_key: str, base_url: str, model: str, *, deny_training: bool = True,
    provider: str = "",
) -> int:
    """Embed any newly indexed chunks (enables dense hybrid retrieval)."""
    state = get_state()
    vectors = {}  # by text: other people may add or delete files meanwhile
    # Vectors from different models can't be mixed.
    if state.embeddings is not None and model == state.embedding_model:
        vectors = {c.text: row for c, row in zip(state.chunks, state.embeddings)}
    pending = state.chunks[len(state.embeddings) if vectors else 0 :]
    if not pending:
        return 0
    made = embed_texts(
        api_key, model, [c.text for c in pending], base_url=base_url,
        deny_training=deny_training, provider=provider,
    )
    vectors.update(zip((c.text for c in pending), made))
    with editing() as state:
        rows = []
        for chunk in state.chunks:
            if chunk.text not in vectors:
                break  # added meanwhile: the next build starts here
            rows.append(vectors[chunk.text])
        state.embeddings = np.asarray(rows, dtype=np.float32) if rows else None
        state.embedded_chunks = len(rows)
        state.embedding_model = model
    return len(pending)


def add_documents(files, replace=()) -> tuple[int, list[str], list[str]]:
    """Index uploads; returns (passages added, errors, names replaced).

    A file named in ``replace`` takes the place of the earlier one.
    """
    errors: list[str] = []
    read: list[tuple[str, list[Chunk]]] = []
    for file in files:
        try:
            chunks = chunk_pages(extract_pages(file.name, file.getvalue()), file.name)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
            continue
        if chunks:
            read.append((file.name, chunks))
        else:
            errors.append(f"{file.name}: no readable text found")
    if not read:
        return 0, errors, []

    added = 0
    replaced: list[str] = []
    with editing() as state:
        earlier = {c.filename for c in state.chunks} & set(replace)
        for name, chunks in read:
            known = {(c.page, c.text) for c in state.chunks if c.filename == name}
            if name in earlier and known != {(c.page, c.text) for c in chunks}:
                remove_file(state, name)
                replaced.append(name)
                known = set()
            # Two uploads in one batch may share a name: the second adds to the first.
            earlier.discard(name)
            for chunk in chunks:
                key = (chunk.page, chunk.text)
                if key not in known:
                    state.chunks.append(chunk)
                    known.add(key)
                    added += 1
        if added:
            state.index = BM25Index.build(state.chunks)
    return added, errors, replaced


def reset_documents(state: AppState) -> None:
    state.chunks = []
    state.index = None
    state.messages = []
    state.chats = []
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
UPLOAD_TYPES = ["pdf", "docx", "txt", "csv", "tsv", "xlsx", "png", "jpg", "jpeg", "webp"]


def _notify(message: str, *, error: bool = False, place: str = "sidebar") -> None:
    """Queue feedback that survives st.rerun()."""
    st.session_state.setdefault("_notices", []).append((message, error, place))


def _show_notices(place: str) -> None:
    remaining = []
    for message, error, target in st.session_state.get("_notices", []):
        if not error:
            st.toast(message, icon=":material/check_circle:")
        elif target == place:
            st.error(message)
        else:
            remaining.append((message, error, target))
    st.session_state["_notices"] = remaining


@st.dialog("Sign in")
def _sign_in_dialog(reason: str, then: str = "") -> None:
    """Sign in without leaving the page. ``then`` is what to go on with."""
    st.write(f"{reason} Ask an admin if you don't have an account.")
    with st.form("login_form", border=False):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    if not submitted:
        return
    try:
        user = sign_in(load_users(), username, password)
    except TooManyAttempts as exc:
        st.error(f"Too many tries. Wait {exc.minutes} "
                 f"minute{'' if exc.minutes == 1 else 's'}, then try again.")
        return
    if user is None:
        st.error("Wrong username or password.")
        return
    st.session_state["auth_user"] = {"username": user.username, "role": user.role}
    st.session_state["_after_sign_in"] = then
    st.rerun()


def _plain(text: str) -> str:
    """Escape Markdown, for user text in button labels and notices."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~:$])", r"\\\1", text)


def _format_token(token: str) -> str:
    return "-".join(token[i : i + 5] for i in range(0, len(token), 5))


def _join_workspace(token: str) -> None:
    path = token_store_path(token)
    path.parent.mkdir(parents=True, exist_ok=True)
    st.session_state["workspace_token"] = token
    st.session_state["workspace_path"] = str(path)
    for key in ("rag_state", "rag_store_mtime", "chat_id"):
        st.session_state.pop(key, None)
    st.rerun()


def _leave_workspace() -> None:
    for key in ("workspace_token", "workspace_path", "rag_state", "rag_store_mtime", "chat_id",
                "_new_token"):
        st.session_state.pop(key, None)
    st.rerun()


def _sign_out() -> None:
    # Forget everything: someone else may sign in from this window next.
    st.session_state.clear()
    st.rerun()


def _render_token_gate(role: str | None) -> None:
    with st.container(key="gate"):
        render_brand()
        render_welcome(
            "Open your workspace",
            "Ask questions about your documents and get answers with page references."
            + (" No account needed." if role in (None, GUEST) else ""),
        )
        with st.form("token_form"):
            entered = st.text_input(
                "Workspace token",
                type="password",
                help="The 20-character token shown when the workspace was created. "
                "Dashes and spaces are ignored.",
            )
            join_clicked = st.form_submit_button("Open workspace", type="primary", width="stretch")
        if join_clicked:
            try:
                token = normalize_workspace_token(entered)
            except ValueError as exc:
                st.error(str(exc))
            else:
                # A wrong token would open as an empty workspace of its own.
                if can(role, "create") or token_store_path(token).exists():
                    _join_workspace(token)
                st.error("No workspace has this token, or it has no documents yet.")
        create = st.session_state.pop("_after_sign_in", "") == "create"
        if role != "viewer" and st.button(
            "Create a new workspace", icon=":material/add:", width="stretch"
        ):
            if can(role, "create"):
                create = True
            else:
                _sign_in_dialog("You need an account to create a workspace.", then="create")
        if create and can(role, "create"):
            st.session_state["_new_token"] = True
            _join_workspace(generate_workspace_token())
        elif create:
            st.warning("Your account can ask questions, but it can't create workspaces.")
        st.caption(
            "Anyone with a workspace's token can read and change its documents, "
            "so treat it like a password."
            if role is None else
            "Anyone with a workspace's token can read its documents and chats, "
            "so treat it like a password."
        )
        if role not in (None, GUEST) and st.button("Sign out", icon=":material/logout:", width="stretch"):
            _sign_out()


def _confirm(message: str, action: str, on_confirm) -> None:
    """Body of a confirmation dialog."""
    st.write(message)
    cancel, confirm = st.columns(2)
    if cancel.button("Cancel", width="stretch", key="confirm_cancel"):
        st.rerun()
    with confirm.container(key="confirm_danger"):
        if st.button(action, width="stretch", key="confirm_action"):
            on_confirm()


@st.dialog("Delete all documents?")
def _clear_dialog() -> None:
    def clear() -> None:
        with editing() as state:
            reset_documents(state)
        _notify("All documents and chats were deleted.")
        st.rerun()

    files = len({chunk.filename for chunk in get_state().chunks})
    _confirm(
        f"This deletes {files} file{'' if files == 1 else 's'} and every chat for everyone "
        "in this workspace. You can't undo it.",
        "Delete all",
        clear,
    )


@st.dialog("Delete this file?")
def _delete_file_dialog(name: str) -> None:
    def delete() -> None:
        with editing() as state:
            remove_file(state, name)
        _notify(f"Deleted {_plain(name)}.")
        st.rerun()

    _confirm(
        f"{_plain(name)} will no longer be searched. Answers already in your chats keep the "
        "passages they used. You can't undo it.",
        "Delete file",
        delete,
    )


@st.dialog("Delete this chat?")
def _delete_chat_dialog(chat_id: str, title: str) -> None:
    def delete() -> None:
        with editing() as state:
            delete_chat(state, chat_id)
            st.session_state["chat_id"] = state.chat_id
        _notify("Chat deleted.")
        st.rerun()

    _confirm(
        f"\"{_plain(title)}\" will be deleted for everyone in this workspace. Your documents "
        "stay. You can't undo it.",
        "Delete chat",
        delete,
    )


@st.dialog("Leave this workspace?")
def _leave_dialog() -> None:
    st.write("Your documents stay saved, but you need this token to get back in. Copy it first.")
    st.code(_format_token(st.session_state["workspace_token"]), language=None)
    _confirm("", "Leave workspace", _leave_workspace)


def _finish_indexing(
    added: int, errors: list[str], place: str, replaced: list[str] | None = None
) -> None:
    """Report the outcome, and redraw so counts and lists are current."""
    for error in errors:
        _notify(_plain(error), error=True, place=place)
    if replaced:
        _notify(f"Replaced {_plain(', '.join(replaced))} with the new version.")
    elif added:
        _notify(f"Documents added ({added} passage{'' if added == 1 else 's'}).")
    elif not errors:
        _notify("Nothing new to add: these documents are already here.")
    # A new widget key empties the file picker.
    st.session_state["_upload_round"] = st.session_state.get("_upload_round", 0) + 1
    st.rerun()


def _render_upload(place: str) -> None:
    files = st.file_uploader(
        "Upload documents",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"files_{place}_{st.session_state.get('_upload_round', 0)}",
        help="PDF, Word, text, spreadsheets and images. Scanned pages and images "
        "need the optional OCR packages (requirements-ocr.txt).",
    )
    replace = True
    existing = {chunk.filename for chunk in get_state().chunks}
    repeated = sorted({file.name for file in files or []} & existing)
    if repeated:
        replace = st.checkbox(
            "Replace the old version",
            value=True,
            key=f"replace_{place}",
            help="Turn off to keep both, for example when two different files share a name.",
        )
        st.caption(f"Already added: {_plain(', '.join(repeated))}")
    if st.button(
        "Add documents",
        type="primary",
        icon=":material/upload_file:",
        disabled=not files,
        width="stretch",
        key=f"add_{place}",
    ):
        with st.spinner("Reading documents ..."):
            added, errors, replaced = add_documents(
                files, replace=repeated if replace else ()
            )
        _finish_indexing(added, errors, place, replaced)


def _render_other_sources() -> None:
    web, drive, sharepoint = st.tabs(["Web", "Drive", "SharePoint"])
    with web:
        url_input = st.text_area(
            "Page addresses, one per line",
            placeholder="https://docs.python.org/3/library/json.html",
            height=80,
        )
        max_pages = st.selectbox(
            "Pages to read per address",
            [10, 25, 50, 100],
            index=1,
            help="Also reads linked pages in the same section of the site, "
            "where the site allows it (robots.txt).",
        )
        if st.button(
            "Add web pages",
            icon=":material/link:",
            disabled=not url_input.strip(),
            width="stretch",
        ):
            with st.spinner("Reading web pages ..."):
                added, errors = index_urls(url_input.splitlines(), max_pages=max_pages)
            _finish_indexing(added, errors, "sidebar")
    with drive:
        configured = Path(
            os.environ.get(CREDENTIALS_ENV_VAR) or DEFAULT_CREDENTIALS_PATH
        ).exists()
        folder_id = st.text_input(
            "Drive folder ID",
            placeholder="1AbC...",
            disabled=not configured,
            help="The last part of the folder's address. Share the folder with your "
            "service account first; subfolders are included.",
        )
        if not configured:
            st.caption(
                "Not set up. Save a service-account key at "
                f"`.streamlit/drive-credentials.json`, or set `{CREDENTIALS_ENV_VAR}`."
            )
        if st.button(
            "Sync Drive folder",
            icon=":material/folder_open:",
            disabled=not configured or not folder_id.strip(),
            width="stretch",
        ):
            with st.spinner("Syncing Drive folder ..."):
                added, errors = sync_drive_folder(folder_id)
            _finish_indexing(added, errors, "sidebar")
    with sharepoint:
        configured = all(
            os.environ.get(name) or get_secret(name)
            for name in (ENV_TENANT_ID, ENV_CLIENT_ID, ENV_CLIENT_SECRET)
        )
        folder_url = st.text_input(
            "SharePoint folder address",
            placeholder="https://contoso.sharepoint.com/sites/...",
            disabled=not configured,
            help="Copy it from the address bar. Subfolders are included.",
        )
        if not configured:
            st.caption(
                f"Not set up. Set `{ENV_TENANT_ID}`, `{ENV_CLIENT_ID}` and "
                f"`{ENV_CLIENT_SECRET}` on the server."
            )
        if st.button(
            "Sync SharePoint folder",
            icon=":material/folder_shared:",
            disabled=not configured or not folder_url.strip(),
            width="stretch",
        ):
            with st.spinner("Syncing SharePoint folder ..."):
                added, errors = sync_sharepoint_folder(folder_url)
            _finish_indexing(added, errors, "sidebar")


def _switch_chat(state: AppState, chat_id: str = "") -> None:
    """Open a saved chat, or a new one without an id."""
    if not (chat_id and open_chat(state, chat_id)):
        start_chat(state)
    st.session_state["chat_id"] = state.chat_id
    st.rerun()


def _render_chats_section(state: AppState, role: str | None) -> None:
    st.header("Chats", anchor=False)
    if st.button(
        "New chat",
        icon=":material/add_comment:",
        width="stretch",
        disabled=not state.messages,
        help=None if state.messages else "You're already in a new chat.",
    ):
        _switch_chat(state)
    chats = list_chats(state)
    if not chats:
        return
    with st.container(key="chat_rows", height=220 if len(chats) > 5 else "content", border=False):
        for chat_id, title in chats:
            is_open = chat_id == state.chat_id
            with st.container(
                key=f"row_{'open' if is_open else 'chat'}_{chat_id}",
                horizontal=True, vertical_alignment="center", gap="small",
            ):
                if st.button(
                    _plain(title), key=f"open_chat_{chat_id}", type="tertiary", width="stretch"
                ) and not is_open:
                    _switch_chat(state, chat_id)
                if can(role, "clear") and st.button(
                    f"Delete chat {_plain(title)}", key=f"delete_chat_{chat_id}",
                    icon=":material/delete:", type="tertiary",
                ):
                    _delete_chat_dialog(chat_id, title)


MAX_FILE_ROWS = 50


def _render_file_list(state: AppState, role: str | None) -> None:
    counts: dict[str, int] = {}
    for chunk in state.chunks:
        counts[chunk.filename] = counts.get(chunk.filename, 0) + 1
    with st.expander(f"Files ({len(counts)})"):
        names = sorted(counts, key=str.lower)
        if len(names) > 10:
            wanted = st.text_input("Find a file", placeholder="Type part of a name").strip().lower()
            names = [name for name in names if wanted in name.lower()]
            if not names:
                st.caption("No file has that name.")
        with st.container(
            key="file_rows", height=320 if len(names) > 7 else "content", border=False
        ):
            for name in names[:MAX_FILE_ROWS]:
                with st.container(horizontal=True, vertical_alignment="center", gap="small"):
                    st.html(
                        f'<div class="doc-item"><span>{html.escape(name)}</span>'
                        f'<span class="doc-count" title="Passages">{counts[name]}</span></div>'
                    )
                    if can(role, "clear") and st.button(
                        f"Delete {_plain(name)}", key=f"delete_file_{name}",
                        icon=":material/delete:", type="tertiary",
                    ):
                        _delete_file_dialog(name)
        if len(names) > MAX_FILE_ROWS:
            st.caption(f"Showing {MAX_FILE_ROWS} of {len(names)}. Search to find the others.")
        if can(role, "clear") and st.button(
            "Delete all documents", icon=":material/delete:", width="stretch"
        ):
            _clear_dialog()


def _render_file_filter(state: AppState) -> list[str]:
    """Let the user limit questions to some files; an empty list means all."""
    names = sorted({chunk.filename for chunk in state.chunks}, key=str.lower)
    if len(names) < 2:
        return []
    # Files can disappear between runs, here or on another device.
    if "file_filter" in st.session_state:
        st.session_state["file_filter"] = [
            name for name in st.session_state["file_filter"] if name in names
        ]
    chosen = st.multiselect(
        "Search in",
        names,
        key="file_filter",
        placeholder="Search in all files, or choose some",
        label_visibility="collapsed",
    )
    return [] if len(chosen) == len(names) else chosen


def _render_documents_section(state: AppState, role: str | None) -> None:
    st.header("Documents", anchor=False)
    _show_notices("sidebar")
    if can(role, "index"):
        if state.chunks:  # with no documents yet, the main page shows the upload box
            _render_upload("sidebar")
        with st.expander("Add from web, Drive or SharePoint"):
            _render_other_sources()
    elif role == GUEST:
        st.caption("You can ask questions without an account.")
        if st.button("Sign in to make changes", icon=":material/login:", width="stretch"):
            _sign_in_dialog("You need an account to add or delete documents.")
    else:
        st.caption("You can ask questions here. Ask an admin or member to add documents.")
    if state.chunks:
        _render_file_list(state, role)


def _render_model_section(state: AppState, role: str | None) -> dict:
    """Draw the model settings and return the ones the question needs."""
    st.header("AI model", anchor=False)
    provider = st.selectbox("Provider", list(PROVIDERS.keys()))
    preset = PROVIDERS[provider]
    warm_up(provider)
    custom_url = st.container()
    model = st.text_input("Model", value=preset["model"], key=f"model_{provider}").strip()
    api_key_input = ""
    if not preset["local"]:
        api_key_input = st.text_input(
            "API key",
            type="password",
            key=f"api_key_{provider}",
            help=f"Kept for this session only. Not needed if {preset['env']} is set on the server.",
        )
    notes = st.container()
    test_slot = st.container()

    with st.expander("Advanced settings"):
        base_url = preset["base_url"]
        if not preset.get("langchain"):
            # A custom provider cannot work without an address, so show it up front.
            with custom_url if provider == "Custom" else st.container():
                base_url = st.text_input(
                    "Base URL",
                    value=preset["base_url"],
                    key=f"base_url_{provider}",
                    placeholder="https://api.example.com/v1",
                    help="Any OpenAI-compatible endpoint, cloud or local.",
                )
        allow_fallback = st.checkbox(
            "Switch model if slow or unavailable",
            value=True,
            help="If the model is retired, rate-limited, silent for 20 seconds or "
            "returns nothing, try another model from the same provider with the "
            "same key. Your documents are never sent to a different provider.",
        )
        privacy_deny = True
        if provider == "OpenRouter":
            privacy_deny = st.checkbox(
                "Block training (OpenRouter)",
                value=True,
                help="Only use hosts that don't train on prompts. Some models may "
                "become unavailable.",
            )
        embedding_model = st.text_input(
            "Embedding model (optional)",
            value=state.embedding_model,
            key=f"embed_model_{provider}",
            help="Also finds passages by meaning, not only by matching words. "
            "Example: text-embedding-3-small.",
        ).strip()
        effective_key = resolve_api_key(api_key_input, provider, base_url, get_secret)
        url_problem = check_base_url(provider, base_url)
        usable = bool(effective_key and model and not url_problem)
        if can(role, "embed") and st.button(
            "Build embeddings",
            icon=":material/scatter_plot:",
            disabled=not (embedding_model and state.chunks and effective_key and not url_problem),
            width="stretch",
        ):
            try:
                with st.spinner("Building embeddings ..."):
                    made = update_embeddings(
                        effective_key, base_url, embedding_model,
                        deny_training=privacy_deny, provider=provider,
                    )
                st.success(f"Embedded {made} passages." if made else "Embeddings are up to date.")
            except Exception as exc:
                st.error(
                    f"{explain_error(exc, provider, embedding_model)} "
                    "Word search still works."
                )

    with notes:
        if url_problem and (base_url or provider != "Custom"):
            st.warning(url_problem)
        elif not effective_key and not server_key_allowed(provider, base_url):
            st.caption("Enter your own key: a key stored on the server is only sent "
                       "to the provider's own address.")
        if model == "openrouter/free" or model.endswith(":free"):
            st.caption("Free models may keep or train on what you send. "
                       "For private documents, use a local model.")
        elif preset.get("langchain") == "google":
            st.caption("Get a key at aistudio.google.com/apikey. On the free tier, Google uses "
                       "your content to improve its products.")
        elif preset["local"]:
            st.caption("Runs on this computer, so your documents stay private.")
    with test_slot:
        if st.button(
            "Test connection",
            icon=":material/network_check:",
            disabled=not usable,
            width="stretch",
        ):
            with st.spinner("Testing ..."):
                report = check_connection(
                    provider, effective_key, base_url, model, deny_training=privacy_deny
                )
            if report["ok"]:
                st.success(report["message"])
            else:
                st.error(report["message"])
                if report["models"]:
                    st.caption("Models your key can use:")
                    st.code("\n".join(report["models"]), language=None, height=200)
    return {
        "provider": provider,
        "model": model,
        "base_url": base_url,
        "effective_key": effective_key,
        "privacy_deny": privacy_deny,
        "allow_fallback": allow_fallback,
        "embedding_model": embedding_model,
    }


def _render_workspace_section(state: AppState) -> None:
    st.header("Workspace", anchor=False)
    auth_user = st.session_state.get("auth_user")
    token = st.session_state.get("workspace_token")
    if auth_user:
        st.caption(f"Signed in as {auth_user['username']} ({auth_user['role']})")
    if token:
        with st.expander("Workspace token"):
            st.code(_format_token(token), language=None)
            st.caption("Enter it on another device to open the same documents. "
                       "Share it only with people who should see them.")
    if st.button("Refresh", icon=":material/refresh:", width="stretch",
                 help="Load changes made on other devices now."):
        _notify("Workspace is up to date.")
        st.rerun()
    is_light = st.session_state["theme"] == "Light"
    if st.button(
        "Dark mode" if is_light else "Light mode",
        icon=":material/dark_mode:" if is_light else ":material/light_mode:",
        width="stretch",
    ):
        st.session_state["theme"] = "Dark" if is_light else "Light"
        with editing():
            pass  # saves the theme with the workspace
        st.rerun()
    if st.button("Leave workspace", icon=":material/meeting_room:", width="stretch"):
        _leave_dialog()
    if auth_user and st.button("Sign out", icon=":material/logout:", width="stretch"):
        _sign_out()
    metrics = state.metrics
    if metrics.queries:
        st.caption(
            f"This session: {metrics.queries} question{'' if metrics.queries == 1 else 's'}, "
            f"{metrics.errors} failed"
        )


def _render_new_token_notice() -> None:
    if not st.session_state.get("_new_token"):
        return
    with st.container(key="new_token"):
        st.warning("Save your workspace token now. It's the only way back to these documents.")
        st.code(_format_token(st.session_state["workspace_token"]), language=None)
        if st.button("I've saved it", icon=":material/check:"):
            st.session_state.pop("_new_token")
            st.rerun()


def _retry_last_question() -> None:
    """Drop the failed turn and ask its question again."""
    with editing() as state:
        if state.messages and state.messages[-1].get("is_error"):
            state.messages.pop()
        if state.messages and state.messages[-1]["role"] == "user":
            st.session_state["pending_question"] = state.messages.pop()["content"]
    st.rerun()


def _render_history(state: AppState, busy: bool) -> None:
    last = len(state.messages) - 1
    for idx, message in enumerate(state.messages):
        author = message["role"]
        content = message["content"]
        ts = message.get("ts", "")
        with st.chat_message(author):
            if author == "user":
                st.markdown(
                    f'<div class="user-bubble">{html.escape(content)}</div>'
                    f'<div class="ts-caption user-ts">{ts}</div>',
                    unsafe_allow_html=True,
                )
            elif message.get("is_error"):
                st.warning(content.strip("_").removesuffix(" Retrieved sources are shown below."))
            else:
                st.markdown(format_citations(content), unsafe_allow_html=True)
                for note in message.get("note", "").splitlines():
                    st.caption(_plain(note))

            if message.get("sources"):
                render_sources_panel(
                    message["sources"], expanded=message.get("sources_expanded", False)
                )
            if idx == last and not busy:
                if author == "user" or message.get("is_error"):
                    # Failed, or stopped before an answer was saved.
                    if st.button("Try again", icon=":material/refresh:", key="retry"):
                        _retry_last_question()
                elif content.strip():
                    render_copy_button(content)
            if author == "assistant" and ts:
                st.markdown(f'<div class="ts-caption">{ts}</div>', unsafe_allow_html=True)


def main() -> None:
    st.set_page_config(
        page_title="DocuAsk", page_icon=":material/description:", layout="centered"
    )
    apply_theme(st.session_state.get("theme", "Dark"))
    try:
        users = load_users()
    except ValueError as exc:
        # Visitors haven't signed in yet: names and roles go to the log only.
        get_logger().error("login misconfigured: %s", exc)
        st.error("Sign-in is not set up correctly. The server log says why.")
        return
    if not users and login_required():
        st.error("Sign-in is not set up yet. Add an account to APP_USERS on the server.")
        return
    signed_in = st.session_state.get("auth_user")
    role = None  # no accounts: everyone may do everything
    if users:
        role = GUEST
        if signed_in:
            account = users.get(signed_in["username"])
            if account is None:  # it was removed
                _sign_out()
            role = signed_in["role"] = account.role
    if not st.session_state.get("workspace_token"):
        _render_token_gate(role)
        return
    theme_shown = st.session_state.get("theme", "Dark")
    state = refresh_state_from_store()
    _live_sync_watcher()
    st.session_state.setdefault("theme", "Dark")
    if st.session_state["theme"] != theme_shown:  # the workspace's saved theme
        apply_theme(st.session_state["theme"])

    with st.sidebar:
        if state.chunks or state.messages or state.chats:
            _render_chats_section(state, role)
            st.divider()
        _render_documents_section(state, role)
        st.divider()
        settings = _render_model_section(state, role)
        st.divider()
        _render_workspace_section(state)

    provider, model = settings["provider"], settings["model"]
    base_url, effective_key = settings["base_url"], settings["effective_key"]
    privacy_deny, allow_fallback = settings["privacy_deny"], settings["allow_fallback"]
    embedding_model = settings["embedding_model"]

    render_top_bar(state, provider, model, ready=effective_key is not None)
    _render_new_token_notice()
    _show_notices("main")
    sync_notice = st.session_state.pop("_sync_notice", None)
    if sync_notice:
        st.toast(sync_notice, icon=":material/sync:")

    if not state.chunks:
        render_welcome(
            "Add your first document",
            "Upload files, then ask questions in plain English. "
            "Every answer shows the page it came from.",
        )
        if can(role, "index"):
            _render_upload("main")
            st.caption("To add web pages or a shared folder, open the sidebar.")
        else:
            st.info("There are no documents yet. Ask an admin or member to add some.")
            if role == GUEST and st.button("Sign in to add documents", icon=":material/login:"):
                _sign_in_dialog("You need an account to add documents.")
        return

    assert state.index is not None

    chosen_files = _render_file_filter(state)
    if len(chosen_files) == 1:
        prompt = f"Ask about {chosen_files[0]}"
    elif chosen_files:
        prompt = f"Ask about {len(chosen_files)} files"
    else:
        prompt = "Ask about your documents"
    question = st.chat_input(prompt, key="question")
    if not question:
        question = st.session_state.pop("pending_question", None)

    _render_history(state, busy=bool(question))

    if not question:
        if not state.messages:
            render_welcome(
                "What would you like to know?",
                "Ask anything about your documents, or start with one of these.",
            )
            with st.container(key="suggestions"):
                for suggestion in (
                    "Summarize the documents",
                    "What are the key topics?",
                    "How many pages are indexed?",
                ):
                    if st.button(suggestion, key=f"suggest_{suggestion}", width="stretch"):
                        st.session_state["pending_question"] = suggestion
                        st.rerun()
            if effective_key is None:
                st.caption("To get written answers, choose a provider and enter an API key "
                           "in the sidebar, under AI model.")
        return

    # Append user message and render it once
    asked_at = datetime.now().strftime("%H:%M")
    question_message = {"role": "user", "content": question, "ts": asked_at}
    add_message(question_message)
    state = get_state()
    # What this question may see: every step below reads ``docs``, not ``state``.
    docs = only_files(state, chosen_files) if chosen_files else state
    with st.chat_message("user"):
        st.markdown(
            f'<div class="user-bubble">{html.escape(question)}</div>'
            f'<div class="ts-caption user-ts">{asked_at}</div>',
            unsafe_allow_html=True,
        )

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
        answer = ""
        used_model = model
        switch_note = ""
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
            planned = plan_query(question, state.messages[:-1], docs.index)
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

            if intent == "metadata":
                file_info: dict[str, dict] = {}
                for c in docs.chunks:
                    if c.filename not in file_info:
                        file_info[c.filename] = {"max_page": c.page, "chunks": 0}
                    file_info[c.filename]["max_page"] = max(file_info[c.filename]["max_page"], c.page)
                    file_info[c.filename]["chunks"] += 1
                inventory_lines = [
                    f"- {name}: {info['max_page']} page{'' if info['max_page'] == 1 else 's'}, "
                    f"{info['chunks']} chunk{'' if info['chunks'] == 1 else 's'}"
                    for name, info in file_info.items()
                ]
                results_ui = [
                    (Chunk(text=f"{info['chunks']} chunks · up to Page {info['max_page']}", filename=name, page=info["max_page"], chunk_id=0), 1.0)
                    for name, info in sorted(file_info.items())
                ]
                latency_ms = (time.time() - t0) * 1000
                # Known facts: answer instantly instead of asking a model.
                answer = (
                    f"**{len(file_info)} source{'' if len(file_info) == 1 else 's'}** "
                    f"indexed, in {len(docs.chunks)} chunks:\n\n" + "\n".join(inventory_lines)
                )
                retrieved = results_ui
                set_activity("Reading file inventory", f"{len(file_info)} file(s) · {len(docs.chunks)} chunks · {latency_ms:.0f} ms")

            elif intent == "summary":
                summary_chunks = select_summary_chunks(docs.chunks)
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
                    docs.index,
                    standalone_query,
                    query_variants,
                )
                # Optional dense half of hybrid retrieval.
                if (
                    docs.embeddings is not None
                    and len(docs.embeddings) == len(docs.chunks)
                    and embed_model
                    and has_key
                ):
                    try:
                        query_vector = np.asarray(
                            # Optional extra: never let it hold up the answer.
                            run_with_deadline(
                                lambda: embed_texts(
                                    effective_key,
                                    embed_model,
                                    [standalone_query],
                                    base_url=base_url,
                                    deny_training=privacy_deny,
                                    provider=provider,
                                ),
                                QUERY_EMBED_TIMEOUT,
                            )[0],
                            dtype=np.float32,
                        )
                        dense = dense_ranking(
                            query_vector, docs.embeddings, docs.chunks
                        )
                        if dense:
                            fused = fuse_rankings(
                                [[c for c, _ in fused], dense]
                            )
                    except Exception:
                        pass
                retrieved = rerank(standalone_query, fused)
                latency_ms = (time.time() - t0) * 1000

                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Fusing results with RRF", f"{len(retrieved)} chunk{'' if len(retrieved) == 1 else 's'} · {latency_ms:.0f} ms")

            if answer:
                answer_placeholder.markdown(format_citations(answer), unsafe_allow_html=True)
            elif not retrieved:
                st.markdown(FALLBACK_ANSWER)
                answer = FALLBACK_ANSWER
            elif not has_key:
                error = MISSING_KEY_ERROR
            else:
                first_token = True
                llm_messages = build_messages(
                    question, results_for_llm, docs.chunks,
                    standalone=standalone_query if rewrite.get("rewritten") else "",
                )

                def on_wait(seconds: float) -> None:
                    set_activity("Waiting for the model", f"{used_model} · {seconds:.0f}s")

                def on_switch(failed: str, following: str, reason: Exception) -> None:
                    nonlocal used_model, switch_note
                    used_model = following
                    switch_note = f"Answered by {following}, because {reason}"
                    set_activity("Trying another model", following)
                    get_logger().info(
                        "model_switch provider=%s from=%s to=%s reason=%s",
                        provider, failed, following, getattr(reason, "kind", "other"),
                    )

                set_activity("Writing answer", model)
                gen_t0 = time.time()
                last_render = 0.0
                for token in generate_answer(
                    effective_key, model, llm_messages, base_url,
                    deny_training=privacy_deny, provider=provider,
                    allow_fallback=allow_fallback, on_wait=on_wait, on_switch=on_switch,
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

            activity_placeholder.empty()

        except Exception as exc:
            error = str(explain_error(exc, provider, used_model))
            activity_placeholder.empty()

        state.metrics.record(latency_ms, len(results_ui), error=bool(error))
        get_logger().info(
            "query user=%s provider=%s model=%s intent=%s retrieved=%d latency_ms=%.1f "
            "rewrite_ms=%.1f ttft_ms=%.1f generation_ms=%.1f error=%s",
            (st.session_state.get("auth_user") or {}).get("username", "local"),
            provider,
            used_model,
            intent,
            len(results_ui),
            latency_ms,
            rewrite_ms,
            ttft_ms,
            generation_ms,
            error or "none",
        )

        # Saved, then redrawn from history: one code path draws every message, so
        # its buttons work the same on a new answer as on an old one.
        message = {
            "role": "assistant",
            "content": error or answer,
            "sources": results_ui,
            # Open the sources when there is no written answer to read.
            "sources_expanded": bool(error) or answer.strip() == FALLBACK_ANSWER,
            "ts": datetime.now().strftime("%H:%M"),
        }
        notes = [switch_note] if switch_note else []
        if chosen_files:
            more = len(chosen_files) - 3
            notes.insert(0, f"Searched only: {', '.join(chosen_files[:3])}"
                         + (f" and {more} more" if more > 0 else ""))
        if error:
            message["is_error"] = True
        elif notes:
            message["note"] = "\n".join(notes)
        add_message(message, answers=question_message)
    st.rerun()


if __name__ == "__main__":
    main()
