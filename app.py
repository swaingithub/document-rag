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
import json
import ipaddress
import os
import re
import secrets
import socket
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, deque
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

import numpy as np
import streamlit as st
from docx import Document
from openpyxl import load_workbook

from auth import can, login_required
import drive
import here
import meaning
import outline
import plan
from sharepoint import ENV_CLIENT_ID, ENV_CLIENT_SECRET, ENV_TENANT_ID
from sharepoint import build_client as build_sharepoint_client
from sharepoint import fetch_file as fetch_sharepoint_file
from sharepoint import iter_folder_files as iter_sharepoint_files
from sharepoint import resolve_folder as resolve_sharepoint_folder
from language import asks_to_explain, script_name, split_long_words
from llm import (
    MISSING_KEY_ERROR,
    NAME_OF_IT,
    STRICT,
    LLMError,
    PROVIDERS,
    QUERY_EMBED_TIMEOUT,
    build_messages,
    check_base_url,
    check_connection,
    embed_texts,
    explain_error,
    generate_answer,
    other_language,
    plain_query,
    plan_query,
    resolve_api_key,
    rewrite_question,
    run_with_deadline,
    refers_back,
    server_key_allowed,
    warm_up,
)
from pdf import OLD_FONTS, old_font_problem, read_pdf_apart, read_upload
from retrieval import (
    BM25Index,
    Chunk,
    LETTERS,
    answering,
    dense_closeness,
    focus,
    gather,
    quoted,
    select_summary_chunks,
)
import privacy
import private_ai
import robots
import sharing
import staying
import storage
from storage import AppState, Chat, Full, Gone, StorageError, only_files
from telemetry import Metrics, get_logger
from text_utils import (
    CITATION_RE,
    FALLBACK_ANSWER,
    clean_url,
    format_citations,
    normalize_answer,
    normalize_math,
)
from ui import (
    apply_theme,
    confirm,
    dialog,
    notify,
    plain,
    render_copy_button,
    render_sources_panel,
    render_status,
    render_welcome,
    show_notices,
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
MAX_SITEMAP_URLS = 5_000
MAX_SITEMAPS = 10
MAX_LINK_PAGES = 100  # pages opened again only for their links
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


def _word_fonts(document) -> list[str]:
    try:
        return sorted(set(re.findall(r'w:ascii="([^"]+)"', document.element.xml)))
    except AttributeError:
        return []


def extract_pages(filename: str, data: bytes) -> list[tuple[int, str]]:
    """Return (page_number, text) pairs for PDF/DOCX/TXT/spreadsheet/image files."""
    suffix = Path(filename).suffix.lower()

    if suffix == ".pdf":
        return _pdf_pages_with_ocr(data, read_upload(data))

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
        text = "\n".join(parts)
        problem = old_font_problem(_word_fonts(document), text)
        if problem:
            raise ValueError(problem)
        return [(1, text)]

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
        words = split_long_words(text)
        if not words:
            continue
        for idx, piece in enumerate(chunk_words(words, size, overlap)):
            body = "".join(piece).strip()
            if body:
                chunks.append(
                    Chunk(text=body, filename=filename, page=page_number, chunk_id=idx)
                )
    return chunks


def joined_text(chunks: list[Chunk]) -> str:
    """The text of one file from its passages, without what they repeat."""
    pages: dict[int, str] = {}
    for chunk in sorted(chunks, key=lambda c: (c.page, c.chunk_id)):
        text, before = chunk.text, pages.get(chunk.page)
        if before is None:
            heading = " · ".join(part for part in (chunk.section, chunk.url) if part)
            pages[chunk.page] = f"{heading}\n{text}" if heading else text
            continue
        for overlap in (CHUNK_OVERLAP_WORDS, WEB_CHUNK_OVERLAP):
            start = "".join(split_long_words(text)[:overlap]).strip()
            if before.endswith(start):
                pages[chunk.page] = before + text[len(start):]
                break
        else:
            pages[chunk.page] = f"{before}\n{text}"
    return "\n\n".join(f"--- Page {page} ---\n{text}" for page, text in pages.items())


def documents_zip(chunks: list[Chunk]) -> bytes:
    """Every document as a text file, for people to keep."""
    files: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        files.setdefault(chunk.filename, []).append(chunk)
    packed = io.BytesIO()
    taken: set[str] = set()
    with zipfile.ZipFile(packed, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, passages in files.items():
            # No folders and no signs that Windows refuses.
            safe = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', "_", name).strip(" .")[:100] or "document"
            entry, number = f"{safe}.txt", 2
            while entry.lower() in taken:
                entry, number = f"{safe} ({number}).txt", number + 1
            taken.add(entry.lower())
            archive.writestr(entry, joined_text(passages))
    return packed.getvalue()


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
        self._in_link = 0
        self._linked = 0  # letters of the section that are links
        self._skip = 0
        self._in_title = False
        self._heading_tag: str | None = None
        self._heading_parts: list[str] = []
        self._heading = ""
        self._body: list[str] = []

    def _flush(self) -> None:
        body = re.sub(r"\s+", " ", " ".join(self._body)).strip()
        if (len(body.split()) >= 8 and self._linked > 0.7 * len(body)
                and not re.search(r"[.!?।:](\s|$)", body)):
            body = ""  # a menu: many links and no sentence
        if body or len(self._heading.split()) >= 5:
            self.sections.append((self._heading or "Introduction", body))
        self._body, self._linked = [], 0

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
            self._in_link += 1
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
        elif tag == "a":
            self._in_link = max(0, self._in_link - 1)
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
            if self._in_link:
                self._linked += len(data.strip())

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


BLOCKED = "the site's rules (robots.txt) don't allow apps to read it"
REFUSED = "the site refuses apps, or the page needs a sign-in"
NO_TEXT = "no readable text was found, maybe because the page is built by JavaScript"
SAVE_IT = ("If you may use it, open the page in your browser, choose Print, then Save as PDF, "
           "and add that file.")


def _why(exc: Exception) -> str:
    """Why a page could not be read, in plain words."""
    code = getattr(exc, "code", None)
    if code in (401, 403):
        return REFUSED
    if code in (404, 410):
        return "the page doesn't exist"
    if code == 429:
        return "the site asks to slow down. Try again later"
    if code and code >= 500:
        return "the site has a problem. Try again later"
    if isinstance(exc, TimeoutError) or "timed out" in str(exc):
        return "the site didn't answer in time"
    return str(exc)


def page_problems(errors: list[tuple[str, str]], found: bool) -> list[str]:
    """One message for each site and reason, not one for each page."""
    groups: dict[tuple[str, str], list[str]] = {}
    for url, reason in errors:
        if reason == NO_TEXT and found:
            continue  # most sites have some pages with only links
        groups.setdefault((urlparse(url).netloc, reason), []).append(url)
    messages = []
    for (site, reason), urls in groups.items():
        what = urls[0] if len(urls) == 1 else f"{len(urls)} pages of {site or 'this list'}"
        hint = f" {SAVE_IT}" if reason in (BLOCKED, REFUSED, NO_TEXT) else ""
        messages.append(f"{what}: {reason}.{hint}")
    return messages


def source_label(url: str, title: str, taken: dict[str, str] | None = None) -> str:
    """What a web page is called here. ``taken`` ({name: address}) keeps two
    pages with the same title apart: files with one name would become one."""
    longest = 60
    title = re.sub(r"\s+", " ", title).strip()
    while len(title) > longest and re.search(r"\s[-|–—·]\s", title):
        title = re.split(r"\s[-|–—·]\s(?!.*\s[-|–—·]\s)", title)[0]  # "Page - Part - Site"
    parsed = urlparse(url)
    label = (title if len(title) <= longest else title[:longest - 2].rsplit(" ", 1)[0] + " …"
             ) or f"{parsed.netloc}{parsed.path.rstrip('/') or '/'}"[-longest:]
    if taken is None:
        return label
    ending = parsed.path.rstrip("/").rsplit("/", 1)[-1][-30:]
    name, number = label, 1
    while taken.setdefault(name, url) != url:
        name = f"{label} ({ending})" if number == 1 and ending else f"{label} ({number})"
        number += 1
    return name


def page_limit(visit: sharing.Visit) -> int | None:
    """No limit without accounts, on someone's own computer or in their browser."""
    return storage.page_limit(visit.space.id) if visit.accounts and not visit.here else None


def refusals(refused: dict[str, int], visit: sharing.Visit) -> list[str]:
    if not refused:
        return []
    limit = page_limit(visit)
    used = len(storage.library(storage.workspace(visit.space.id) or visit.space).chunks)
    if len(refused) > 3:  # a whole website, for example
        return [
            f"{len(refused):,} documents were not added, because the workspace is full: "
            f"{used:,} of its {limit:,} pages are in use. Delete files, or ask the app's "
            "admin for more."
        ]
    return [
        f"{name}: not added, it needs {pages:,} pages. This workspace has {used:,} of its "
        f"{limit:,} pages in use. Delete files, or ask the app's admin for more."
        for name, pages in refused.items()
    ]


def save_found(found: list[Chunk], errors: list[str]) -> int:
    """Save what was read from the web or a folder; returns how many pages were new."""
    visit = sharing.allowed("edit") if found else None
    if visit is None:
        return 0
    try:
        added, refused = storage.add_passages(
            visit.space.id, found, visit.name, page_limit(visit))
    except Full as exc:
        errors.append(str(exc))
        return 0
    errors += refusals(refused, visit)
    return added


def discover_sitemap_urls(
    origin: str, prefix: str, allow_private: bool = False
) -> list[str]:
    """Find docs pages under a path using /sitemap.xml (one index level)."""
    found: list[str] = []
    pending = [f"{origin}/sitemap.xml"]
    seen_maps: set[str] = set()

    while pending and len(seen_maps) < MAX_SITEMAPS and len(found) < MAX_SITEMAP_URLS:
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
            pending.extend(locs[:MAX_SITEMAPS])
        else:
            for loc in locs:
                if urlparse(loc).path.startswith(prefix):
                    found.append(loc)
                if len(found) >= MAX_SITEMAP_URLS:
                    break
    return found


def host_of(url: str) -> str:
    return urlparse(url).netloc.lower().removeprefix("www.")


def page_key(url: str) -> str:
    """The same for addresses that lead to the same page."""
    parsed = urlparse(clean_url(urldefrag(url)[0]))
    return f"{host_of(url)}{parsed.path.rstrip('/')}" + (
        f"?{parsed.query}" if parsed.query else "")


@dataclass
class Site:
    """What is known about the website of the pasted addresses."""

    pages: dict[str, str] = field(default_factory=dict)  # page_key: address, in reading order
    mapped: set[str] = field(default_factory=set)  # sites whose own list of pages was found
    tried: set[str] = field(default_factory=set)  # page_keys that have nothing to add
    opened: set[str] = field(default_factory=set)  # page_keys whose links are known
    names: dict[str, str] = field(default_factory=dict)  # what pages are called: address

    def add(self, url: str) -> bool:
        key = page_key(url)
        if key in self.pages:
            return False
        self.pages[key] = clean_url(urldefrag(url)[0])
        return True

    def depth(self) -> int:
        """How many folders deep the site first splits into parts."""
        for depth in (1, 2, 3):
            if len({section_of(url, depth) for url in self.pages.values()}) > 1:
                return depth
        return 1

    def sections(self) -> dict[str, int]:
        """The parts of the site with their number of pages; {} when there is only one."""
        depth = self.depth()
        parts = Counter(section_of(url, depth) for url in self.pages.values())
        return dict(parts.most_common(50)) if len(parts) > 1 else {}

    def within(self, sections: list[str]) -> list[str]:
        """The page_keys of the chosen sections, or of all."""
        depth = self.depth()
        return [key for key, url in self.pages.items()
                if not sections or section_of(url, depth) in sections]


def section_of(url: str, depth: int) -> str:
    parsed = urlparse(url)
    folders = [part for part in parsed.path.split("/") if part][:-1][:depth]
    return f"{host_of(url)}/" + "".join(f"{part}/" for part in folders)


def _scopes(urls: list[str]) -> tuple[list[tuple[str, str, str]], list[str], list[tuple[str, str]]]:
    """(scheme, site, path) to stay within, the usable addresses, and the problems."""
    scopes, usable, errors = [], [], []
    for url in filter(None, (raw.strip() for raw in urls)):
        if not url.startswith(("http://", "https://")):
            errors.append((url, "only http/https URLs are supported"))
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
        usable.append(url)
    return scopes, usable, errors


def look_at_site(urls: list[str], site: Site, allow_private: bool = False) -> None:
    """Fill in ``site`` with the pages the site itself lists in its sitemap."""
    scopes, usable, _errors = _scopes(urls)
    for url in usable:  # what was asked for comes first
        site.add(url)
    for scheme, netloc, prefix in dict.fromkeys(scopes):
        place = f"{netloc}{prefix}"
        if place in site.mapped:
            continue
        listed = discover_sitemap_urls(f"{scheme}://{netloc}", prefix, allow_private=allow_private)
        for page in listed:
            if host_of(page) == host_of(f"//{netloc}"):
                site.add(page)
        if listed:
            site.mapped.add(place)


def read_pages(
    urls: list[str],
    max_pages: int = MAX_CRAWL_PAGES,
    allow_private: bool = False,
    *,
    have: frozenset[str] = frozenset(),
    site: Site | None = None,
    sections: list[str] | None = None,
    on_progress=lambda _done, _of: None,
) -> tuple[list[Chunk], list[tuple[str, str]]]:
    """Read up to ``max_pages`` pages that are new, and split them into sections.
    Returns the passages and (address, reason) of each page without any.

    Pages come from the addresses, the sitemap and links in the same part of
    the site. ``have`` holds the page_keys the workspace already has: they are
    skipped, so asking again goes on where it stopped. ``site`` remembers what
    was learned for the next time.
    Web chunks are smaller than file chunks to keep prompt tokens low.
    """
    site = site if site is not None else Site()
    found: list[Chunk] = []
    scopes, _usable, errors = _scopes(urls)
    look_at_site(urls, site, allow_private)
    depth = site.depth()
    queue = deque(site.pages)
    visited = looked_at = 0
    while queue and visited < max_pages:
        key = queue.popleft()
        url = site.pages[key]
        if sections and section_of(url, depth) not in sections:
            continue
        # A page we have is opened again only where links are the only way on.
        only_links = key in have or key in site.tried
        if only_links and (key in site.opened or looked_at >= MAX_LINK_PAGES or any(
            f"{netloc}{prefix}" in site.mapped and host_of(url) == host_of(f"//{netloc}")
            for _scheme, netloc, prefix in scopes
        )):
            continue
        problem = ""
        if not allow_private and not is_public_url(url):
            problem = "only public URLs are allowed"
        elif not robots.allowed(url, lambda at: fetch_url(at, allow_private=allow_private)[2]):
            problem = BLOCKED
        if problem:
            if not only_links:
                errors.append((url, problem))
                site.tried.add(key)
            continue
        if only_links:
            looked_at += 1
        else:
            visited += 1
            on_progress(visited, max_pages)
        site.opened.add(key)
        time.sleep(CRAWL_DELAY)  # be polite to the docs server
        try:
            final_url, content_type, data = fetch_url(url, allow_private=allow_private)
        except Exception as exc:
            if not only_links:
                errors.append((url, _why(exc)))
                if getattr(exc, "code", None) in (401, 403, 404, 410):
                    site.tried.add(key)
            continue

        before = len(found)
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
            final_url = clean_url(final_url)
            label = source_label(final_url, parser.title, site.names)

            for section_idx, (heading, body) in enumerate(parser.sections, start=1):
                # A headline says something by itself; "Follow us" and "More" don't.
                if only_links or max(len(body.split()), len(heading.split())) < 5:
                    continue
                for chunk in chunk_pages(
                    [(section_idx, f"{heading}\n{body}")],
                    label,
                    size=WEB_CHUNK_WORDS,
                    overlap=WEB_CHUNK_OVERLAP,
                ):
                    chunk.url = final_url
                    chunk.section = heading
                    found.append(chunk)

            for href in parser.links:
                link = urldefrag(urljoin(final_url, href))[0]
                parsed_link = urlparse(link)
                if parsed_link.scheme not in ("http", "https") or parsed_link.query:
                    continue
                if any(
                    parsed_link.scheme == scheme
                    and host_of(link) == host_of(f"//{netloc}")
                    and parsed_link.path.startswith(prefix)
                    for scheme, netloc, prefix in scopes
                ):
                    if site.add(link):
                        queue.append(page_key(link))

        elif only_links:
            continue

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
            errors.append((url, f"this kind of file can't be read ({content_type or 'unknown'})"))

        # Nothing on it, or the text belongs to the address it leads to.
        if not only_links and (len(found) == before or page_key(final_url) != key):
            site.tried.add(key)
            if len(found) == before and (not errors or errors[-1][0] != url):
                errors.append((url, NO_TEXT))
    return found, errors


def read_urls(
    urls: list[str], max_pages: int = MAX_CRAWL_PAGES, allow_private: bool = False, **options
) -> tuple[list[Chunk], list[str]]:
    """``read_pages`` in one go, with the problems as messages for people."""
    found, errors = read_pages(urls, max_pages, allow_private, **options)
    return found, page_problems(errors, bool(found))


SAVE_EVERY = 10  # pages; a click while reading ends it, and must not lose much


def add_web_pages(
    urls: list[str], max_pages: int, have: frozenset[str], site: Site, sections: list[str],
    on_progress,
) -> tuple[int, list[str], bool]:
    """Read and save bit by bit; returns (passages added, problems, whether any text was found)."""
    skip, added, done, any_text = set(have), 0, 0, False
    unread: list[tuple[str, str]] = []
    messages: list[str] = []
    while done < max_pages and not messages:
        read = 0

        def count(number: int, _of: int) -> None:
            nonlocal read
            read = number
            on_progress(done + number, max_pages)

        found, errors = read_pages(
            urls, min(SAVE_EVERY, max_pages - done), have=frozenset(skip), site=site,
            sections=sections, on_progress=count)
        unread += errors
        any_text = any_text or bool(found)
        added += save_found(found, messages)  # a full workspace ends it
        # What failed for now is not tried again before the next click.
        skip |= {page_key(c.url) for c in found} | {page_key(url) for url, _why in errors}
        done += read
        if read == 0:
            break
    return added, page_problems(unread, any_text) + messages, any_text


def _drive_pages(name: str, path: Path, on_progress) -> list[tuple[int, str]]:
    if path.suffix != ".pdf":
        return extract_pages(name, path.read_bytes())
    pages = read_pdf_apart(
        path, lambda number, of: on_progress(f"Reading {name}: page {number:,} of {of:,}"))
    if sum(len(text.strip()) for _number, text in pages) < OCR_MIN_TEXT_CHARS:
        raise ValueError("has no text, only pictures of pages, which can't be searched")
    return pages


def _free_name(name: str, taken) -> str:
    """Another file may have this name already: "report (2).pdf"."""
    path, number, free = Path(name), 1, name
    while free in taken:
        number += 1
        free = f"{path.stem} ({number}){path.suffix}"
    return free


def add_from_drive(links: list[str], on_progress) -> tuple[int, list[str], list[str]]:
    """Read files from Drive and save each one's text and link at once.

    A file that is already here is read again. Returns (pages added, names
    replaced by a new version, errors).
    """
    added, replaced, errors = 0, [], []
    if sharing.current_visit().here:  # they are read from a temporary file on the server
        return 0, [], ["Adding files from Google Drive needs an account."]
    for link in links:
        try:
            items = drive.list_items(drive.parse_link(link))
        except (drive.DriveError, OSError) as exc:
            errors.append(str(exc) or f"{link}: could not be opened")
            continue
        for item, _private in items:
            try:
                with drive.downloaded(item, on_progress) as (name, path, private):
                    visit = sharing.allowed("edit")
                    if visit is None:
                        return added, replaced, errors
                    here = {s["drive"]: known for known, s in
                            storage.file_sources(visit.space.id).items() if "drive" in s}
                    if private and item.id not in here and not storage.claim_drive_file(
                        item.id, visit.key
                    ):
                        raise drive.DriveError(
                            f"{name} is private and was added to the app by someone else. Ask "
                            "them to add it here.")
                    pages = _drive_pages(name, path, on_progress)
                # Reading took a while: look again at what is allowed and there.
                visit = sharing.allowed("edit")
                if visit is None:
                    return added, replaced, errors
                here = {s["drive"]: known for known, s in
                        storage.file_sources(visit.space.id).items() if "drive" in s}
                taken = {c.filename for c in storage.library(visit.space).chunks}
                shown = here.get(item.id) or _free_name(name, taken)
                chunks = chunk_pages(pages, shown)
                for chunk in chunks:
                    chunk.url = item.url
                new, names, refused = storage.add_files(
                    visit.space.id, [(shown, chunks)], visit.name, replace=[shown],
                    limit=page_limit(visit),
                    sources={shown: {"drive": item.id, "link": item.url, "read": storage.now()}},
                )
                added += new
                replaced += names
                errors += refusals(refused, visit)
            except Full as exc:
                return added, replaced, [*errors, str(exc)]
            except drive.DriveError as exc:
                errors.append(str(exc))
            except Exception as exc:
                errors.append(f"{item.name or 'A file from Drive'}: {exc}")
    return added, replaced, errors


def _run_drive(links: list[str]) -> None:
    progress = st.empty()
    progress.info("Opening Google Drive ...")
    added, replaced, errors = add_from_drive(links, lambda text: progress.info(plain(text)))
    progress.empty()
    _finish_indexing(added, errors, "sidebar", replaced)


def _update_web_page(name: str, url: str) -> None:
    """Read a page again and put it in the place of the old one, such as today's news."""
    with st.spinner("Reading the page again ..."):
        found, errors = read_pages([url], 1, site=Site())
    visit = sharing.allowed("edit")
    if visit is None:
        return
    if not found:
        why = errors[0][1] if errors else NO_TEXT
        notify(f"{plain(name)} was not updated: {why}", error=True)
        return
    for chunk in found:
        chunk.filename = name  # its title can be another one today
    try:
        added, _replaced, refused = storage.add_files(
            visit.space.id, [(name, found)], visit.name, replace=[name], limit=page_limit(visit))
    except Full as exc:
        notify(str(exc), error=True)
        return
    for problem in refusals(refused, visit):
        notify(problem, error=True)
    if not refused:
        notify(f"{plain(name)} is up to date." if added else f"{plain(name)} hasn't changed.")


def read_sharepoint_folder(folder_url: str) -> tuple[list[Chunk], list[str]]:
    """The passages of every supported file under a SharePoint folder."""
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
        return [], [f"SharePoint: {exc}"]
    for entry in entries:
        label = str(entry.get("name") or entry.get("id") or "file")
        try:
            name, data = fetch_sharepoint_file(client, entry)
            pages = extract_pages(name, data)
        except Exception as exc:
            errors.append(f"{label}: {exc}")
            continue
        found.extend(chunk_pages(pages, name))
    return found, errors


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------

def get_secret(name: str) -> str | None:
    """Read a Streamlit secret without failing when no secrets file exists."""
    try:
        value = st.secrets.get(name)
    except Exception:
        return None
    return str(value) if value else None


def update_embeddings(
    workspace_id: str, api_key: str, base_url: str, model: str, *,
    deny_training: bool = True, provider: str = "", hide: bool = True,
) -> int:
    """Embed the passages that have no vector yet (enables search by meaning)."""
    protection = privacy.load_protection(workspace_id)
    if protection.secret:
        raise LLMError("private", "AI is off in this workspace. Nothing was sent.")
    pending = storage.passages_to_embed(workspace_id, model)
    if not pending:
        return 0
    mask = privacy.Mask(protection.words, personal=hide)
    made = embed_texts(
        api_key, model,
        [mask.hide(text) for _id, text in pending], base_url=base_url,
        deny_training=deny_training, provider=provider,
    )
    if sharing.allowed("edit") is None:
        return 0
    storage.save_vectors(workspace_id, model, {p: v for (p, _t), v in zip(pending, made)})
    return len(pending)


LARGE_UPLOAD = 5_000_000


def read_documents(files) -> tuple[list[tuple[str, list[Chunk]]], list[str]]:
    """The passages of each upload, as (name, passages), and what went wrong."""
    errors: list[str] = []
    read: list[tuple[str, list[Chunk]]] = []
    for file in files:
        try:
            if file.size > LARGE_UPLOAD:
                storage.give_memory_back()  # reading it needs a lot for a moment
            chunks = chunk_pages(extract_pages(file.name, file.getvalue()), file.name)
        except Exception as exc:
            errors.append(f"{file.name}: {exc}")
            continue
        if chunks:
            read.append((file.name, chunks))
        else:
            errors.append(f"{file.name}: no readable text found")
    return read, errors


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


@dialog("Delete all documents?")
def _clear_dialog(files: int) -> None:
    def clear() -> None:
        visit = sharing.allowed("manage")
        if visit:
            storage.clear_workspace(visit.space.id, visit.name)
            notify("All documents and chats were deleted.")
            st.rerun()

    confirm(
        f"This deletes {files} file{'' if files == 1 else 's'} and every chat for everyone "
        "in this workspace. You can't undo it.",
        "Delete all",
        clear,
    )


@dialog("Delete this file?")
def _delete_file_dialog(name: str) -> None:
    def delete() -> None:
        visit = sharing.allowed("edit")
        if visit:
            storage.remove_file(visit.space.id, name, visit.name)
            notify(f"Deleted {plain(name)}.")
            st.rerun()

    confirm(
        f"{plain(name)} will no longer be searched. Answers already in your chats keep the "
        "passages they used. You can't undo it.",
        "Delete file",
        delete,
    )


def _may_delete_chat(visit: sharing.Visit, chat: Chat) -> bool:
    return can(visit.role, "edit") or bool(visit.key) and chat.creator == visit.key


@dialog("Delete this chat?")
def _delete_chat_dialog(chat: Chat) -> None:
    def delete() -> None:
        visit = sharing.allowed("ask")
        if visit and _may_delete_chat(visit, chat):
            storage.delete_chat(visit.space.id, chat.id, visit.name)
            if st.session_state.get("chat_id") == chat.id:
                st.session_state.pop("chat_id")
            notify("Chat deleted.")
            st.rerun()

    confirm(
        f"\"{plain(chat.title)}\" will be deleted for everyone in this workspace. Your documents "
        "stay. You can't undo it.",
        "Delete chat",
        delete,
    )


def _finish_indexing(
    added: int, errors: list[str], place: str, replaced: list[str] | None = None
) -> None:
    """Report the outcome, and redraw so counts and lists are current."""
    for error in errors:
        notify(plain(error), error=True, place=place)
    if replaced:
        notify(f"Replaced {plain(', '.join(replaced))} with the new version.")
    elif added:
        notify(f"Documents added ({added} passage{'' if added == 1 else 's'}).")
    elif not errors:
        notify("Nothing new to add: these documents are already here.")
    # A new widget key empties the file picker.
    st.session_state["_upload_round"] = st.session_state.get("_upload_round", 0) + 1
    st.rerun()


def read_picked(picked: list[dict], workspace_id: str
                ) -> tuple[list[tuple[str, list[Chunk]]], list[str]]:
    """Like ``read_documents``, for files that came through ``here.pick_files``."""
    read, errors = [], []
    for item in picked:
        name = str(item.get("name") or "document")
        if item.get("error"):
            errors.append(f"{name}: {item['error']}")
            continue
        found = here.take_file(str(item.get("ticket")), workspace_id)
        if found is None:
            errors.append(f"{name}: was not received. Add it again")
            continue
        kind, data = found
        try:
            if kind == "text":
                pages = [(number, str(text)) for number, text in enumerate(json.loads(data), 1)]
                pages = _pdf_pages_with_ocr(b"", pages)
            else:
                here.check_unzipped(name, data)
                storage.give_memory_back()
                pages = extract_pages(name, data)
            chunks = chunk_pages(pages, name)
        except ValueError as exc:
            errors.append(f"{name}: {exc}")
            continue
        except Exception as exc:
            get_logger().warning("upload not read: %s", type(exc).__name__)
            errors.append(f"{name}: can't be read, the file seems to be damaged")
            continue
        if chunks:
            read.append((name, chunks))
        else:
            errors.append(f"{name}: no readable text found")
    return read, errors


def _save_read(read, errors: list[str], place: str, replace) -> None:
    """Save what was read, and show how it went."""
    visit = sharing.allowed("edit")
    if visit is None:
        return
    added, replaced = 0, []
    if read:
        try:
            added, replaced, refused = storage.add_files(
                visit.space.id, read, visit.name, replace=replace, limit=page_limit(visit))
            errors += refusals(refused, visit)
        except Full as exc:
            errors.append(str(exc))
    _finish_indexing(added, errors, place, replaced)


def _render_upload(state: AppState, place: str, visit: sharing.Visit) -> None:
    if here.available and visit.accounts:
        picked = here.pick_files(f"pick_{place}", visit.space.id, UPLOAD_TYPES, OLD_FONTS)
        if picked:
            with st.spinner("Saving documents ..."):
                read, errors = read_picked(picked, visit.space.id)
            _save_read(read, errors, place, [name for name, _chunks in read])
        return
    files = st.file_uploader(
        "Upload documents",
        type=UPLOAD_TYPES,
        accept_multiple_files=True,
        key=f"files_{place}_{st.session_state.get('_upload_round', 0)}",
        help="PDF, Word, text, spreadsheets and images. Scanned pages and images "
        "need the optional OCR packages (requirements-ocr.txt).",
    )
    replace = True
    existing = {chunk.filename for chunk in state.chunks}
    repeated = sorted({file.name for file in files or []} & existing)
    if repeated:
        replace = st.checkbox(
            "Replace the old version",
            value=True,
            key=f"replace_{place}",
            help="Turn off to keep both, for example when two different files share a name.",
        )
        st.caption(f"Already added: {plain(', '.join(repeated))}")
    if st.button(
        "Add documents",
        type="primary",
        icon=":material/upload_file:",
        disabled=not files,
        width="stretch",
        key=f"add_{place}",
    ):
        with st.spinner("Reading documents ..."):
            read, errors = read_documents(files)
        _save_read(read, errors, place, repeated if replace else ())


def _render_web_pages(state: AppState, visit: sharing.Visit) -> None:
    typed = st.text_area(
        "Page addresses, one per line",
        placeholder="https://docs.python.org/3/library/json.html",
        height=80,
    )
    urls = [line.strip() for line in typed.splitlines() if line.strip()]
    # What was learned about these addresses; other addresses start afresh.
    asked = (visit.space.id, *urls)
    if st.session_state.get("_site_for") != asked:
        st.session_state["_site_for"], st.session_state["_site"] = asked, Site()
        st.session_state.pop("web_sections", None)
        st.session_state["_section_names"] = {}
    site: Site = st.session_state["_site"]
    if site.mapped or len(site.pages) > len(urls):
        have = frozenset(page_key(c.url) for c in state.chunks if c.url)
        parts = site.sections()
        chosen = []
        if parts:
            one_site = len({name.partition("/")[0] for name in parts}) == 1
            # Kept as first shown: a choice is forgotten when its name changes,
            # and links can lead to more pages while reading.
            shown = st.session_state["_section_names"]
            for name, number in parts.items():
                path = name.partition("/")[2]
                short = (f"/{path}" if path else "Main pages") if one_site else name
                shown.setdefault(name, f"{short} ({number:,})")

            chosen = st.multiselect(
                "Sections", sorted(parts, key=list(shown).index), key="web_sections",
                format_func=lambda name: shown.get(name, name),
                placeholder="All, or choose some",
            )
        keys = site.within(chosen)
        done = sum(key in have for key in keys)
        left = sum(key not in have and key not in site.tried for key in keys)
        found_so_far = "" if site.mapped else " found so far"
        st.caption(f"{done:,} of {len(keys):,} pages{found_so_far} added. "
                   + (f"{left:,} left to read." if left else "Nothing is left to read."))
    else:
        have, chosen = frozenset(page_key(c.url) for c in state.chunks if c.url), []
        if st.button("See what's on the site", icon=":material/travel_explore:",
                     disabled=not urls, width="stretch"):
            with st.spinner("Looking at the site ..."):
                look_at_site(urls, site)
            if not site.mapped:
                notify("This site has no list of its pages. You can still add them: "
                       "the app follows the links.", error=True)
            st.rerun()
    max_pages = st.selectbox(
        "New pages to read",
        [10, 25, 50, 100],
        index=1,
        help="Also reads other pages in the same part of the site, where the site allows it "
        "(robots.txt). Pages you already have are skipped, so adding again goes on where it "
        "stopped. To read a changed page again, delete it under Files first.",
    )
    if st.button("Add web pages", icon=":material/link:", disabled=not urls, width="stretch"):
        bar = st.progress(0.0, "Reading web pages ...")
        added, errors, any_text = add_web_pages(
            urls, max_pages, have, site, chosen,
            lambda done, of: bar.progress(
                (done - 1) / of, f"Reading page {done} of up to {of} ..."),
        )
        if not any_text and not errors:
            notify("Nothing is left to read there: you have all pages the app can find.")
            st.rerun()
        _finish_indexing(added, errors, "sidebar")


def _render_other_sources(state: AppState, visit: sharing.Visit) -> None:
    web_tab, drive_tab, sharepoint_tab = st.tabs(["Web", "Drive", "SharePoint"])
    with web_tab:
        _render_web_pages(state, visit)
    with drive_tab:
        links = st.text_area(
            "Google Drive links, one per line", height=80,
            placeholder="https://drive.google.com/file/d/...",
            help="Files or folders. The document stays in Drive; the app keeps its text and the "
            f"link. PDFs up to {drive.MAX_PDF_BYTES // 1_000_000} MB, other files up to "
            f"{drive.MAX_OTHER_BYTES // 1_000_000} MB.",
        )
        address = drive.app_address()
        st.caption(
            "In Drive, choose Share, then General access: **Anyone with the link**."
            + (f" For private files, share them with `{address}` instead." if address else "")
        )
        if st.button(
            "Add from Drive", icon=":material/add_to_drive:", disabled=not links.strip(),
            width="stretch",
        ):
            _run_drive([link for link in links.splitlines() if link.strip()][:20])
    with sharepoint_tab:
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
                found, errors = read_sharepoint_folder(folder_url)
            _finish_indexing(save_found(found, errors), errors, "sidebar")


def _switch_chat(chat_id: str = "") -> None:
    """Open a saved chat, or a new one without an id."""
    st.session_state["chat_id"] = chat_id or secrets.token_hex(4)
    st.rerun()


MAX_CHAT_ROWS = 15


def _render_chats_section(state: AppState, visit: sharing.Visit) -> None:
    st.header("Chats", anchor=False)
    if st.button(
        "New chat",
        icon=":material/add_comment:",
        width="stretch",
        disabled=not state.messages,
        help=None if state.messages else "You're already in a new chat.",
    ):
        _switch_chat()
    if not state.chats:
        return
    chats = state.chats
    if len(chats) > MAX_CHAT_ROWS:
        wanted = st.text_input("Find a chat", placeholder="Type part of a question").strip().lower()
        chats = [chat for chat in chats if wanted in chat.title.lower()]
        if not chats:
            st.caption("No chat has that text.")
    with st.container(
        key="chat_rows", height=220 if len(chats) > 5 else "content", border=False
    ):
        for chat in chats[:MAX_CHAT_ROWS]:
            is_open = chat.id == state.chat_id
            with st.container(
                key=f"row_{'open' if is_open else 'chat'}_{chat.id}",
                horizontal=True, vertical_alignment="center", gap="small",
            ):
                if st.button(
                    plain(chat.title), key=f"open_chat_{chat.id}", type="tertiary",
                    width="stretch",
                ) and not is_open:
                    _switch_chat(chat.id)
                if _may_delete_chat(visit, chat) and st.button(
                    f"Delete chat {plain(chat.title)}", key=f"delete_chat_{chat.id}",
                    icon=":material/delete:", type="tertiary",
                ):
                    _delete_chat_dialog(chat)
    if len(chats) > MAX_CHAT_ROWS:
        st.caption(f"Showing the latest {MAX_CHAT_ROWS} of {len(chats)}.")
    if visit.space.chat_days is not None:
        st.caption(f"Each chat clears {storage.span(visit.space.chat_days)} after its last message.")


MAX_FILE_ROWS = 50


def _render_file_list(state: AppState, visit: sharing.Visit) -> None:
    counts: dict[str, int] = {}
    web: dict[str, str] = {}  # files that are one web page, which can be read again
    for chunk in state.chunks:
        counts[chunk.filename] = counts.get(chunk.filename, 0) + 1
        if web.setdefault(chunk.filename, chunk.url) != chunk.url:
            web[chunk.filename] = ""
    with st.expander(f"Files ({len(counts)})", expanded=len(counts) <= 7):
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
                    source = state.sources.get(name, {})
                    link = source.get("link", "")
                    label = html.escape(name)
                    if link.startswith("https://"):
                        label = (f'<a href="{html.escape(link)}" target="_blank" '
                                 f'rel="noopener noreferrer" title="Open in Google Drive">'
                                 f'{label}</a>')
                    st.html(
                        f'<div class="doc-item"><span>{label}</span>'
                        f'<span class="doc-count" title="Passages">{counts[name]}</span></div>'
                    )
                    if link and can(visit.role, "edit") and st.button(
                        f"Update {plain(name)}", key=f"update_file_{name}",
                        icon=":material/sync:", type="tertiary",
                    ):
                        st.session_state["_update"] = link
                        st.rerun()
                    page = "" if link else web.get(name, "")
                    if page and can(visit.role, "edit") and st.button(
                        f"Update {plain(name)}", key=f"update_file_{name}",
                        icon=":material/sync:", type="tertiary",
                    ):
                        st.session_state["_update_page"] = (name, page)
                        st.rerun()
                    if can(visit.role, "edit") and st.button(
                        f"Delete {plain(name)}", key=f"delete_file_{name}",
                        icon=":material/delete:", type="tertiary",
                    ):
                        _delete_file_dialog(name)
        if len(names) > MAX_FILE_ROWS:
            st.caption(f"Showing {MAX_FILE_ROWS} of {len(names)}. Search to find the others.")
        if visit.here:
            sharing.render_delete_here("files")
        elif can(visit.role, "manage") and st.button(
            "Delete all documents", icon=":material/delete:", type="tertiary"
        ):
            _clear_dialog(len(counts))
    limit = page_limit(visit)
    if limit is not None and can(visit.role, "edit"):
        st.caption(f"{len(state.chunks):,} of {limit:,} pages used")
    note = sharing.clearing_note(visit.space)
    if note:
        st.caption(note)
    if can(visit.role, "edit"):
        chunks = state.chunks
        st.download_button(
            "Download as text", lambda: documents_zip(chunks), file_name="docuask-documents.zip",
            mime="application/zip", icon=":material/download:", width="stretch",
            on_click="ignore",
            help="The text of every document, one file each. The original files aren't kept "
                 "here, so keep those yourself.",
        )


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


def _render_documents_section(state: AppState, visit: sharing.Visit) -> None:
    st.header("Documents", anchor=False)
    show_notices("sidebar")
    update = st.session_state.pop("_update", None)
    if update and can(visit.role, "edit"):
        _run_drive([update])
    page = st.session_state.pop("_update_page", None)
    if page and can(visit.role, "edit"):
        _update_web_page(*page)
        st.rerun()
    if can(visit.role, "edit"):
        if state.chunks:  # with no documents yet, the main page shows the upload box
            with st.expander("Add files"):
                _render_upload(state, "sidebar", visit)
        with st.expander("Add from web" if visit.here else "Add from web, Drive or SharePoint"):
            if visit.here:
                _render_web_pages(state, visit)
                st.caption("With an account you can also add files from Google Drive.")
            else:
                _render_other_sources(state, visit)
    elif visit.user is None:
        st.caption("You can ask questions without an account.")
        if st.button("Sign in to make changes", icon=":material/login:", width="stretch"):
            sharing.sign_in_dialog("You need an account to add or delete documents.")
    else:
        st.caption("You can read and ask questions here. "
                   "To add documents, ask the owner to make you an editor.")
    if state.chunks:
        _render_file_list(state, visit)


def _team_member(visit: sharing.Visit) -> str:
    """Whose daily questions these are. Guests of a workspace share theirs."""
    if visit.here:
        return visit.key or sharing.TRYING
    return visit.key or f"guests of {visit.space.id}"


def _daily(visit: sharing.Visit, policy: privacy.Policy) -> int:
    """How many questions a day that is, with the team's key."""
    if visit.here and not visit.key:
        return storage.sign_up_rules().questions
    return policy.daily


def _pick_model(provider: str, key: str, *, others: bool) -> str:
    """Choose one of the provider's known models. ``others``: or type a name."""
    preset = PROVIDERS[provider]
    about = preset.get("about", {})

    def described(name: str) -> str:
        return f"{name.split('/')[-1]} · {about[name][0]}" if name in about else name

    chosen = st.selectbox(
        "Model", privacy.models(provider), key=key, format_func=described,
        accept_new_options=others, help=preset.get("limits"),
    )
    if chosen in about:
        st.caption(f"{about[chosen][1]} {preset['limit']}")
    return (chosen or preset["model"]).strip()


def _render_private_model_section(visit: sharing.Visit, policy: privacy.Policy) -> dict:
    """Private mode: only approved providers, at their own address."""
    settings = {
        "provider": "", "model": "", "base_url": "", "effective_key": None, "team": False,
        "privacy_deny": STRICT, "allow_fallback": True, "embedding_model": "",
        "policy": policy, "hide": policy.hide, "here": False,
    }
    if not policy.approved:
        st.caption("No AI provider is approved yet. Ask the app's admin.")
        return settings
    provider = policy.approved[0]
    if len(policy.approved) > 1:
        provider = st.selectbox("Provider", policy.approved)
    preset = PROVIDERS[provider]
    warm_up(provider)
    model = privacy.models(provider)[0]
    if len(privacy.models(provider)) > 1:
        model = _pick_model(provider, f"private_model_{provider}", others=False)
    team = privacy.team_key(provider)
    typed = ""
    if team:
        daily = _daily(visit, policy)
        left = max(0, daily - storage.questions_today(_team_member(visit)))
        whose = ("" if visit.user else " for everyone without an account" if visit.here
                 else " for all guests of this workspace")
        st.caption(f"{provider}, with the team's key. {left} of {daily} questions left "
                   f"today{whose}.")
    elif not preset["local"]:
        typed = st.text_input(
            f"{provider} API key", type="password", key=f"api_key_{provider}",
            help="Kept for this session only. An admin can save one key for everyone instead.",
        )
        note = privacy.PROMISES[provider]
        st.caption(f"{note.note} [Open its settings]({note.link})")
    key = team or resolve_api_key(typed, provider, preset["base_url"], get_secret)
    settings.update(
        provider=provider, model=model, base_url=preset["base_url"], effective_key=key,
        team=bool(team), hide=policy.hide and not preset["local"],
    )
    return settings


ONLINE_AI = "Online AI"


def _render_model_section(state: AppState, visit: sharing.Visit) -> dict:
    """Draw the model settings and return the ones the question needs."""
    settings = _render_model_choice(state, visit)
    if settings["here"] or settings["provider"]:
        st.radio("Answers", ["Detailed", "Short"], key="answer_length", horizontal=True,
                 captions=["Explained in full", "Only the main point"])
    settings["detailed"] = st.session_state.get("answer_length") != "Short"
    return settings


def _render_model_choice(state: AppState, visit: sharing.Visit) -> dict:
    policy = privacy.load_policy(visit.accounts)
    nobody = {
        "provider": "", "model": "", "base_url": "", "effective_key": None, "team": False,
        "privacy_deny": STRICT, "allow_fallback": False, "embedding_model": "",
        "policy": policy, "hide": False, "here": False,
    }
    if privacy.load_protection(visit.space.id).secret:
        st.caption("AI is off in this workspace. You get the matching passages, and nothing is "
                   "sent to an AI provider.")
        return nobody
    if private_ai.available:
        where = st.radio("Who writes the answers", [ONLINE_AI, private_ai.NAME], key="who_writes",
                         index=int(private_ai.chosen()),
                         captions=["Better answers, with a daily limit",
                                   "On your own computer, with no limit"])
        private_ai.choose(where == private_ai.NAME)
        if where == private_ai.NAME:
            st.caption("The model runs in this browser, so no AI company sees your questions or "
                       "documents. You choose one of three sizes on the page and download it "
                       "once. A copy in your Downloads folder is for your other browsers.")
            st.caption("It makes more mistakes than online AI, so check the source under each "
                       "answer.")
            return {**nobody, "model": private_ai.NAME, "here": True}
    if policy.private:
        return _render_private_model_section(visit, policy)
    names = list(PROVIDERS)
    provider = st.selectbox("Provider", names, index=names.index("Groq"))
    preset = PROVIDERS[provider]
    warm_up(provider)
    custom_url = st.container()
    if preset.get("about"):
        model = _pick_model(provider, f"model_{provider}", others=True)
    else:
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
        hide = st.checkbox(
            "Hide personal details", value=policy.hide,
            help="Phone numbers, email addresses, Aadhaar, PAN, bank accounts and cards are "
            "replaced before anything is sent, and put back in the answer. Names aren't hidden.",
        ) if not preset["local"] else False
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
        if can(visit.role, "edit") and st.button(
            "Build embeddings",
            icon=":material/scatter_plot:",
            disabled=not (embedding_model and state.chunks and effective_key and not url_problem),
            width="stretch",
        ):
            try:
                with st.spinner("Building embeddings ..."):
                    made = update_embeddings(
                        visit.space.id, effective_key, base_url, embedding_model,
                        deny_training=privacy_deny, provider=provider, hide=hide,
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
        "policy": policy,
        "hide": hide,
        "team": False,
        "here": False,
    }


def _render_view_section(visit: sharing.Visit) -> None:
    is_light = st.session_state["theme"] == "Light"
    if st.button(
        "Dark mode" if is_light else "Light mode",
        icon=":material/dark_mode:" if is_light else ":material/light_mode:",
        width="stretch",
    ):
        st.session_state["theme"] = "Dark" if is_light else "Light"
        if can(visit.role, "manage"):  # what others see first
            storage.set_theme(visit.space.id, st.session_state["theme"])
        st.rerun()
    sharing.render_leaving(visit)
    metrics = st.session_state["metrics"]
    if metrics.queries:
        st.caption(
            f"This session: {metrics.queries} question{'' if metrics.queries == 1 else 's'}, "
            f"{metrics.errors} failed"
        )


# After this long without an answer, a question was abandoned and not just slow.
ABANDONED_SECONDS = 180


def _may_retry(message: dict) -> bool:
    if message["role"] == "assistant":
        return bool(message.get("is_error"))
    return (message["visitor"] == st.session_state["visitor"]
            or storage.now() - message["at"] > ABANDONED_SECONDS)


def _retry(visit: sharing.Visit, chat_id: str, message: dict) -> None:
    """Drop the failed turn and ask its question again."""
    question = storage.drop_failed_turn(visit.space.id, chat_id, message["id"])
    if question:
        st.session_state["pending_question"] = question
    st.rerun()


def _ask_next(question: str, fresh: bool = False) -> None:
    st.session_state["pending_question"] = question
    st.session_state["_fresh"] = fresh  # don't show a saved answer


def _searched_only(files: list[str]) -> str:
    more = len(files) - 3
    return f"Searched only: {', '.join(files[:3])}" + (f" and {more} more" if more > 0 else "")


def _private_job(visit: sharing.Visit, chat_id: str) -> dict | None:
    """The question this visitor's own browser is answering in this chat."""
    job = st.session_state.get("_private_job")
    if job and (job["workspace"], job["chat"]) == (visit.space.id, chat_id):
        return job
    st.session_state.pop("_private_job", None)  # they went elsewhere: "Try again" is shown there
    return None


def _save_private_answer(visit: sharing.Visit, job: dict, written: dict) -> None:
    """Save what the visitor's browser wrote, and say so: the app can't check it.

    It is never used again for someone else's question, unlike online answers.
    """
    st.session_state.pop("_private_job", None)
    error = written["error"]
    wider = None if error else private_ai.second_look(job, written["text"])
    if wider:
        st.session_state["_private_job"] = wider
        st.rerun()  # the browser looks through more of the documents
    answer = "" if error else private_ai.finish(job, written["text"])
    notes = [_searched_only(job["files"])] if job["files"] else []
    if not error and answer != FALLBACK_ANSWER and not answer.startswith(private_ai.NEAREST):
        whose = f"{visit.name}'s" if visit.name else "the asker's own"
        section = "" if job["summary"] else private_ai.source_of(job, answer).section
        if section:  # it often names what the question only describes
            notes.append(f"From the section: {section}")
        notes.append(f"Written by private AI on {whose} computer. Check it against the source.")
        wrong = private_ai.made_up_numbers(CITATION_RE.sub("", answer), job)
        if wrong:
            notes.append(f"Careful: {', '.join(wrong)} is not in these passages.")
        if job["missing"]:
            notes.append(f"Not in these passages: {', '.join(job['missing'])}. "
                         "The answer may be about something else.")
    message = {
        "role": "assistant", "content": error or answer, "sources": job["sources"],
        "sources_expanded": bool(error) and "You stopped" not in error,
        "sent": {"provider": "", "parts": []}, "note": "\n".join(notes),
    }
    if error:
        message["is_error"] = True
        lines = [] if job["summary"] else answering(job["question"], job["passages"])
        if lines:
            message["line"], message["sources_expanded"] = quoted(lines), False
    st.session_state["metrics"].record(job["latency_ms"], len(job["sources"]), error=bool(error))
    get_logger().info("query private_ai retrieved=%d error=%s", len(job["sources"]), bool(error))
    storage.add_message(visit.space.id, job["chat"], message, question=job["question_id"])
    st.rerun()


def _bubble(question: str, by: str, at: str) -> str:
    caption = f"{html.escape(by)} · {at}" if by else at
    return (f'<div class="asked">{html.escape(question)}</div>'
            f'<div class="ts-caption">{caption}</div>')


@dialog("What was sent", width="large")
def _sent_dialog(sent: dict) -> None:
    st.write(f"This is everything that went to **{plain(sent['provider'])}** for this answer. "
             "Words in {{double brackets}} were hidden there; the app put the real ones back.")
    for part in sent["parts"]:
        st.subheader(part["purpose"], anchor=False)
        st.caption(f"Model: {plain(part['model'])}")
        st.code(part["text"], language=None, wrap_lines=True, height=280)
        if part["instructions"] and st.toggle(
            "Show the app's instructions to the model", key=f"instructions_{part['purpose']}"
        ):
            st.code(part["instructions"], language=None, wrap_lines=True, height=280)


def _retry_button(visit: sharing.Visit, chat_id: str, message: dict) -> None:
    if st.button("Try again", icon=":material/refresh:", key="retry"):
        _retry(visit, chat_id, message)


def _choose_private_ai() -> None:
    st.session_state["who_writes"] = private_ai.NAME  # as if chosen under "AI model"


def _without_ai(visit: sharing.Visit, chat_id: str, message: dict, offer: bool) -> None:
    """Nobody did anything wrong: the search answers alone until an AI is chosen."""
    st.caption("This line of your documents fits best." if message.get("line") else
               "No single line answers this. These passages of your documents fit best.")
    if not offer:
        return
    if private_ai.available:
        st.markdown("**Want the answer in full sentences?** A free AI can write it on your own "
                    "computer. You download it once.")
        if st.button("Use the free Private AI", icon=":material/computer:", key="use_private_ai",
                     on_click=_choose_private_ai):
            _retry(visit, chat_id, message)
        st.caption("Or add an API key for an online AI under **AI model**, at the top.")
    else:
        st.caption("For answers in full sentences, add an API key under **AI model**, at the top.")


def _best_line(message: dict) -> None:
    """The line that answers, above the reason why no AI wrote about it."""
    if message.get("line"):
        with st.container(key=f"line_{message['id']}"):
            st.markdown(format_citations(message["line"]), unsafe_allow_html=True)


def _render_history(state: AppState, visit: sharing.Visit, busy: bool) -> None:
    last = len(state.messages) - 1
    for idx, message in enumerate(state.messages):
        author = message["role"]
        content = message["content"] if message["content"].strip() else FALLBACK_ANSWER
        ts = message.get("ts") or sharing.when(message["at"])
        with st.chat_message(author):
            if author == "user":
                st.markdown(
                    _bubble(content, message.get("by", ""), ts), unsafe_allow_html=True
                )
            elif content == MISSING_KEY_ERROR:
                _best_line(message)
                _without_ai(visit, state.chat_id, message, offer=idx == last and not busy)
            elif message.get("is_error"):
                _best_line(message)
                st.warning(content.strip("_").removesuffix(" Retrieved sources are shown below."))
            else:
                _best_line(message)
                with st.container(key=f"prose_{message['id']}"):
                    st.markdown(format_citations(content), unsafe_allow_html=True)
                if message.get("reused"):
                    st.caption(f"Saved answer from {sharing.when(message['reused'])}. "
                               "The documents haven't changed since.")
                for note in message.get("note", "").splitlines():
                    st.caption(plain(note))

            if message.get("sources"):
                render_sources_panel(
                    message["sources"], expanded=message.get("sources_expanded", False),
                    question=state.messages[idx - 1]["content"] if idx else "",
                )
            if author == "user":
                if idx == last and not busy:
                    if _may_retry(message):  # stopped before an answer was saved
                        _retry_button(visit, state.chat_id, message)
                    else:
                        st.caption("The answer is being written ...")
                continue
            with st.container(
                key="answer_actions" if idx == last else f"answer_actions_{message['id']}",
                horizontal=True, vertical_alignment="center", gap="small",
            ):
                if idx == last and not busy:
                    if _may_retry(message):
                        _retry_button(visit, state.chat_id, message)
                    elif content.strip():
                        render_copy_button(content)
                        if message.get("reused") and idx:
                            st.button("Get a new answer", icon=":material/refresh:", key="fresh",
                                      type="tertiary", on_click=_ask_next,
                                      args=(state.messages[idx - 1]["content"], True))
                if "sent" in message:
                    if not message["sent"]["parts"]:
                        st.caption(":material/lock: Nothing was sent to an AI provider")
                    elif st.button("See what was sent", key=f"sent_{message['id']}",
                                   icon=":material/visibility:", type="tertiary"):
                        _sent_dialog(message["sent"])


def main() -> None:
    st.set_page_config(
        page_title="DocuAsk", page_icon=":material/description:", layout="centered"
    )
    apply_theme(st.session_state.get("theme", "Light"))
    st.session_state["_dialog_open"] = False  # a full redraw closes any dialog
    st.session_state.setdefault("visitor", secrets.token_hex(8))
    st.session_state.setdefault("metrics", Metrics())
    try:
        storage.purge()  # before anything is shown
        sharing.recognise()
        visit = sharing.current_visit()
        nobody = login_required() and not sharing.all_accounts()
    except ValueError as exc:
        # Visitors haven't signed in yet: names and roles go to the log only.
        get_logger().error("login misconfigured: %s", exc)
        st.error("Sign-in is not set up correctly. The server log says why.")
        return
    except StorageError as exc:
        get_logger().error("storage: %s", exc)
        st.error(str(exc))
        return
    if nobody:
        st.error("Sign-in is not set up yet. Add an account to APP_USERS on the server.")
        return
    if st.session_state.get("auth_user") and visit.user is None:
        sharing.sign_out()  # the account was removed or its password changed
    st.session_state.pop("_backup", None)  # only while its dialog is open
    staying.send_cookie()
    if visit.accounts:  # elsewhere the token would be needed again
        staying.pause_when_forgotten(easy=visit.user is None or "_session_token" in st.session_state)
    sharing.warn_admin(visit)
    invitation = st.query_params.get("invite")
    if invitation:
        sharing.render_invitation(visit, invitation)
        return
    if visit.role is None:
        if st.session_state.pop("_here", None):  # it left the memory; the browser has it
            st.session_state.pop("workspace_id", None)
            st.session_state["_open_here"] = True
        if st.session_state.pop("workspace_id", None):
            st.session_state["_gate_note"] = "You no longer have access to this workspace."
        sharing.render_gate(visit)
        return
    try:
        _render_workspace(visit)
    except Gone:  # deleted while this page was being drawn
        st.session_state["_gate_note"] = "This workspace was deleted."
        sharing.leave()
    except Full as exc:  # not even a question can be saved
        st.error(str(exc))


EXAMPLE = Path(__file__).with_name("web") / "example.json"


@st.cache_data(show_spinner=False)
def example() -> dict:
    """A made-up document with questions, for visitors who want to look first."""
    return json.loads(EXAMPLE.read_text("utf-8"))


def _suggestions(state: AppState) -> list[str]:
    if {chunk.filename for chunk in state.chunks} == {example()["name"]}:
        return example()["ask"]
    return ["Summarize the documents", "What are the key topics?", "How many pages are indexed?"]


def _render_workspace(visit: sharing.Visit) -> None:
    space = visit.space
    if st.session_state.pop("_example", False):
        name = example()["name"]
        _save_read([(name, chunk_pages(list(enumerate(example()["pages"], 1)), name))], [],
                   "sidebar", ())
    storage.touch(space)
    chat_id = st.session_state.setdefault(
        "chat_id", st.session_state.pop("_chat_before", "") or secrets.token_hex(4))
    # Read before the contents, so a change in between is noticed later.
    seen = storage.signal(space.id, chat_id)
    if seen is None:
        raise Gone
    state = storage.load_state(space, chat_id)
    if "theme" not in st.session_state:
        st.session_state["theme"] = space.theme
        apply_theme(space.theme)

    with st.sidebar:
        sharing.render_workspace_name(visit, chat_id, seen)
        st.divider()
        if state.chunks or state.messages or state.chats:
            _render_chats_section(state, visit)
            st.divider()
        _render_documents_section(state, visit)
        st.divider()
        with st.popover("Workspace", icon=":material/tune:", width="stretch"):
            with st.container(key="menu_workspace"):
                sharing.render_workspace_section(visit)
        with st.popover(plain(visit.user.username) if visit.user else "More",
                        icon=":material/account_circle:", width="stretch"):
            with st.container(key="menu_account"):
                _render_view_section(visit)

    with st.container(key="topbar", horizontal=True, vertical_alignment="center",
                      horizontal_alignment="distribute"):
        status = st.empty()
        with st.container(horizontal=True, width="content", gap="small"):
            with st.popover("AI model", icon=":material/neurology:"):
                settings = _render_model_section(state, visit)
            sharing.render_share_button(visit)

    provider, model = settings["provider"], settings["model"]
    base_url, effective_key = settings["base_url"], settings["effective_key"]
    privacy_deny, allow_fallback = settings["privacy_deny"], settings["allow_fallback"]
    embedding_model = settings["embedding_model"]
    detailed = settings["detailed"]
    here = settings["here"]  # the visitor's own browser writes the answers

    protection = privacy.load_protection(space.id)
    render_status(status, state, model, ready=here or effective_key is not None, ai_off=protection.secret)
    sharing.render_new_token()
    sharing.forget_in_browser()
    show_notices("main")

    if not state.chunks:
        render_welcome(
            "Add your first document",
            "Upload files, then ask questions in plain English. "
            "Every answer shows the page it came from.",
        )
        if can(visit.role, "edit"):
            _render_upload(state, "main", visit)
            st.caption(sharing.clearing_note(space) if visit.here
                       else "To add web pages or a shared folder, open the sidebar.")
        else:
            st.info("There are no documents yet. Ask the owner or an editor to add some.")
            if visit.user is None and st.button(
                "Sign in to add documents", icon=":material/login:"
            ):
                sharing.sign_in_dialog("You need an account to add documents.")
        return

    assert state.index is not None
    meaning.prepare(state.index)  # ready by the time someone has typed a question

    chosen_files = _render_file_filter(state)
    if len(chosen_files) == 1:
        prompt = f"Ask about {chosen_files[0]}"
    elif chosen_files:
        prompt = f"Ask about {len(chosen_files)} files"
    else:
        prompt = "Ask about your documents"
    question = st.chat_input(prompt, key="question")
    local = provider in PROVIDERS and PROVIDERS[provider]["local"]
    secret_words = [] if local else protection.words
    if protection.secret:
        st.bottom.caption(":material/lock: AI is off here: nothing is sent to an AI provider")
    elif here:
        st.bottom.caption(":material/lock: Private AI: answers are written on your computer, and "
                          "nothing is sent to an AI provider")
    elif provider in privacy.PROMISES and effective_key is None and not local:
        # For the others, the warning below has to come before a key is entered.
        st.bottom.caption(":material/lock: Search only: nothing is sent to an AI provider")
    elif provider:
        safe = settings["policy"].private or provider in privacy.PROMISES
        st.bottom.caption(f":material/{'lock' if safe else 'info'}: " + privacy.label(
            provider, settings["policy"], settings["hide"], bool(secret_words)))
    if not question:
        question = st.session_state.pop("pending_question", None)
    fresh = st.session_state.pop("_fresh", False)
    job = _private_job(visit, chat_id) if here else None
    if job and question:
        st.toast("Wait for the answer, or stop it first.", icon=":material/hourglass_empty:")
        question = None

    _render_history(state, visit, busy=bool(question or job))
    if here:
        written = private_ai.show(job)
        if written:
            _save_private_answer(visit, job, written)

    if not question:
        if not state.messages:
            render_welcome(
                "What would you like to know?",
                "Ask anything about your documents, or start with one of these.",
            )
            with st.container(key="suggestions"):
                for suggestion in _suggestions(state):
                    # A callback, so the click counts even when someone else's
                    # question has just taken the place of these buttons.
                    st.button(suggestion, key=f"suggest_{suggestion}", width="stretch",
                              on_click=_ask_next, args=(suggestion,))
            if effective_key is None and not protection.secret and not here:
                st.caption("To get written answers, choose a provider and enter an API key "
                           "under AI model, at the top.")
        return

    # Append user message and render it once
    question_id = storage.add_message(
        space.id, chat_id, {"role": "user", "content": question, "by": visit.name},
        creator=visit.key, visitor=st.session_state["visitor"],
    )
    earlier = [m for m in storage.messages(space.id, chat_id) if m["id"] != question_id]
    # What this question may see: every step below reads ``docs``, not ``state``.
    docs = only_files(state, chosen_files) if chosen_files else state
    with st.chat_message("user"):
        st.markdown(
            _bubble(question, visit.name, sharing.when(storage.now())), unsafe_allow_html=True
        )

    has_key = effective_key is not None and not protection.secret
    embed_model = (embedding_model or "").strip() or state.embedding_model
    if settings["policy"].private:
        embed_model = ""  # only the question and the best passages are sent
    mask = None
    if settings["hide"] or secret_words:
        mask = privacy.Mask(secret_words, personal=settings["hide"])
    sent: dict = {"provider": "", "parts": []}  # shown by "See what was sent"

    def record(purpose: str, messages: list[dict]) -> None:
        sent["provider"] = provider
        sent["parts"].append({
            "purpose": purpose, "model": model,
            "instructions": "\n\n".join(m["content"] for m in messages if m["role"] == "system"),
            "text": "\n\n".join(m["content"] for m in messages if m["role"] != "system"),
        })

    def spent(name: str, tokens: int) -> None:
        if settings["team"]:
            storage.count_spent(provider, name, tokens)

    # ---- The same question again: nothing is sent and nothing is counted ----
    planned = plan_query(question, earlier, docs.index)
    # What the question wants decides what is searched, how much is sent and how to answer.
    form = plan.form_of(question, docs.index)
    if form == "overview" and earlier and refers_back(question):
        form = "explain"  # "and the second one?" is about the chat, not about the source
    if form == "overview" and (planned is None or planned["intent"] != "metadata"):
        planned = {"standalone_query": question, "query_variants": [question],
                   "intent": "summary"}
    elif form and form != "overview" and planned and planned["intent"] == "summary":
        planned = {**planned, "intent": "qa"}  # "What is a summary statistic?"
    mark = ""
    # A follow-up means something else in each chat, and file facts are instant.
    if has_key and (planned["intent"] != "metadata" if planned else not earlier):
        mark = storage.answer_mark(space, question, chosen_files,
                                   f"{provider} {model}{'' if detailed else ' short'}")
        saved = None if fresh else storage.saved_answer(space.id, mark)
        if saved:
            storage.add_message(space.id, chat_id, {
                "role": "assistant", "content": saved["content"],
                "sources": saved.get("sources", []), "note": saved.get("note", ""),
                "sent": sent, "reused": saved["at"],
            }, question=question_id)
            if settings["team"]:
                storage.count_spent("", storage.REUSED, 0)
            st.session_state["metrics"].record(0.0, len(saved.get("sources", [])), error=False)
            get_logger().info("query reused provider=%s model=%s", provider, model)
            st.rerun()

    # ---- Assistant turn ----
    with st.chat_message("assistant"):
        activity_placeholder = st.empty()
        with st.container(key="prose_new"):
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
            if has_key and (planned is None or planned["intent"] != "metadata"):
                policy = privacy.load_policy(visit.accounts)
                privacy.check(policy, provider, base_url, model)
                if privacy.load_protection(space.id) != protection:
                    raise LLMError("private", "The protection of this workspace has just changed. "
                                              "Nothing was sent. Ask again.")
                if settings["team"] and not storage.count_question(
                    _team_member(visit), _daily(visit, policy)
                ):
                    raise LLMError("limit", (
                        f"Today's {_daily(visit, policy)} questions with the team's key are used up. "
                        "They start again tomorrow, or ask the app's admin for more."))
            if planned is None and not has_key:
                planned = plain_query(question, earlier)  # without a key, or with AI off
            if planned is not None:
                rewrite = planned
                set_activity("Query ready", f"intent: {rewrite['intent']} · no rewrite needed")
            else:
                set_activity("Rewriting query", "resolving pronouns & typos")
                rewrite_t0 = time.time()
                rewrite = rewrite_question(
                    question, earlier, effective_key, model, base_url,
                    deny_training=privacy_deny, provider=provider, scripts=docs.index.scripts,
                    mask=mask,
                    on_send=lambda messages: record("To understand the question", messages),
                    on_spent=spent,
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
                        file_info[c.filename] = {"max_page": c.page, "chunks": 0, "web": bool(c.url)
                                                 and "drive.google" not in c.url}
                    file_info[c.filename]["max_page"] = max(file_info[c.filename]["max_page"], c.page)
                    file_info[c.filename]["chunks"] += 1
                def counted(number: int, thing: str) -> str:
                    return f"{number:,} {thing}{'' if number == 1 else 's'}"

                # A web page is one page, however many parts it was read in.
                pages = sum(1 if info["web"] else info["max_page"] for info in file_info.values())
                inventory_lines = [
                    f"- {name}: " + ("web page" if info["web"]
                                     else counted(info["max_page"], "page"))
                    + f", {counted(info['chunks'], 'passage')}"
                    for name, info in file_info.items()
                ]
                results_ui = [
                    (Chunk(text=f"{info['chunks']} passages", filename=name, page=info["max_page"], chunk_id=0), 1.0)
                    for name, info in sorted(file_info.items())
                ]
                latency_ms = (time.time() - t0) * 1000
                # Known facts: answer instantly instead of asking a model.
                answer = (
                    f"**{counted(pages, 'page')}** in {counted(len(file_info), 'source')}, read as "
                    f"{counted(len(docs.chunks), 'passage')}:\n\n" + "\n".join(inventory_lines)
                )
                if NAME_OF_IT.search(question.lower()):
                    # As code: "(example)" and "[1]" in a name are no formulas.
                    names = [f"`{name.replace('`', chr(39))}`" for name in list(file_info)[:20]]
                    answer = f"It is called {names[0]}." if len(file_info) == 1 else "\n".join(
                        [f"These {len(file_info)} documents are here:\n",
                         *(f"- {name}" for name in names)])
                retrieved = results_ui
                set_activity("Reading file inventory", f"{len(file_info)} file(s) · {len(docs.chunks)} chunks · {latency_ms:.0f} ms")

            elif intent == "summary":
                # Its chapters or headlines say more about a source than a few of its pages.
                about = outline.named(
                    standalone_query, private_ai.asked_about(standalone_query), docs.chunks)
                parts = outline.structures(about, {
                    name: sharing.day(at) for name, at in storage.files_added(space.id).items()})
                if not parts and len(about) < len(docs.chunks):
                    parts = outline.headings(about, docs.chunks)
                known = {source.filename for source in parts}
                summary_chunks = [
                    # The small AI in a browser reads slowly.
                    *(outline.as_passages(parts, 3_500) if here else outline.as_passages(parts)),
                    *select_summary_chunks([c for c in about if c.filename not in known],
                                           4 if parts else 12)]
                if parts and not has_key and not here:
                    answer = outline.as_answer(parts)
                retrieved = [(c, 1.0) for c in summary_chunks]
                latency_ms = (time.time() - t0) * 1000
                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Reading what the documents are made of", f"{latency_ms:.0f} ms")

            else:
                # Always retrieve so sources can be shown even without an API key.
                closeness = None  # how far each passage stands out by its meaning
                # Optional dense half of hybrid retrieval.
                if (
                    docs.embeddings is not None
                    and len(docs.embeddings) == len(docs.chunks)
                    and embed_model
                    and has_key
                ):
                    try:
                        searched = mask.hide(standalone_query) if mask else standalone_query
                        record("To search by meaning", [{"role": "user", "content": searched}])
                        query_vector = np.asarray(
                            # Optional extra: never let it hold up the answer.
                            run_with_deadline(
                                lambda: embed_texts(
                                    effective_key,
                                    embed_model,
                                    [searched],
                                    base_url=base_url,
                                    deny_training=privacy_deny,
                                    provider=provider,
                                ),
                                QUERY_EMBED_TIMEOUT,
                            )[0],
                            dtype=np.float32,
                        )
                        closeness = dense_closeness(query_vector, docs.embeddings)
                    except Exception:
                        pass
                # Across languages only the translated words can be in the text.
                translated = other_language(question, docs.index.scripts)
                if docs.index.headings is None:
                    docs.index.headings = outline.sections(docs.chunks)
                wanted = " ".join(query_variants) if translated else standalone_query
                if closeness is None:
                    vectors = meaning.of(docs.index)
                    closeness = vectors.closeness(
                        wanted, docs.index.headings.titles) if vectors else None
                wide = gather(docs.index, [standalone_query, *query_variants], closeness,
                              docs.index.headings)
                needs = plan.HOW[form or ("explain" if asks_to_explain(question) else "fact")]
                retrieved = focus(wanted, wide, needs.letters if detailed else LETTERS,
                                  meaning.table(), needs.floor)
                if translated and not retrieved:
                    languages = ", ".join(script_name(s) for s in docs.index.scripts)
                    switch_note = (f"Nothing matched. The documents use: {languages}. "
                                   "Asking in that language may find more.")
                latency_ms = (time.time() - t0) * 1000

                results_for_llm = sorted(
                    retrieved,
                    key=lambda r: (r[0].filename, r[0].page, r[0].chunk_id),
                )
                results_ui = retrieved
                set_activity("Choosing the best sentences", f"from {len(wide)} "
                             f"passage{'' if len(wide) == 1 else 's'} · {latency_ms:.0f} ms")

            if answer:
                answer_placeholder.markdown(format_citations(answer), unsafe_allow_html=True)
            elif not retrieved:
                st.markdown(FALLBACK_ANSWER)
                answer = FALLBACK_ANSWER
            elif protection.secret:
                answer = "AI is off in this workspace. These passages match your question best."
                answer_placeholder.markdown(answer)
            elif here:
                st.session_state["_private_job"] = {
                    **private_ai.prepare(
                        question, standalone_query,
                        results_for_llm if intent == "summary" else wide, docs.chunks,
                        summary=intent == "summary", detailed=detailed, form=form,
                        facts=outline.counts(parts) if intent == "summary" else ""),
                    "workspace": space.id, "chat": chat_id, "question_id": question_id,
                    "sources": results_ui, "files": chosen_files, "latency_ms": latency_ms,
                }
                st.rerun()  # the browser writes the answer now
            elif not has_key:
                error = MISSING_KEY_ERROR
            else:
                first_token = True
                llm_messages = build_messages(
                    question, results_for_llm, docs.chunks,
                    standalone=standalone_query if rewrite.get("rewritten") else "",
                    detailed=detailed, how=plan.HOW[form].how if form else "",
                )

                if mask is not None:
                    llm_messages = mask.hide_messages(llm_messages)
                record("To write the answer", llm_messages)
                shown = mask.show if mask is not None else str

                def on_wait(seconds: float) -> None:
                    set_activity("Waiting for the model", f"{used_model} · {seconds:.0f}s")

                def on_switch(failed: str, following: str, reason: Exception) -> None:
                    nonlocal used_model, switch_note
                    used_model = following
                    switch_note = f"Answered by {following}, because {reason}"
                    sent["parts"][-1]["model"] += f", then {following}"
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
                    on_spent=spent,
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
                            format_citations(shown(full_answer))
                            + '<span class="stream-caret"></span>',
                            unsafe_allow_html=True,
                        )
                generation_ms = (time.time() - gen_t0) * 1000
                answer = normalize_answer(shown(full_answer))
                # Final render without the streaming caret.
                answer_placeholder.markdown(
                    format_citations(answer),
                    unsafe_allow_html=True,
                )

            activity_placeholder.empty()

        except Exception as exc:
            error = str(explain_error(exc, provider, used_model))
            activity_placeholder.empty()

        st.session_state["metrics"].record(latency_ms, len(results_ui), error=bool(error))
        get_logger().info(
            "query user=%s provider=%s model=%s intent=%s retrieved=%d latency_ms=%.1f "
            "rewrite_ms=%.1f ttft_ms=%.1f generation_ms=%.1f error=%s",
            visit.user.username if visit.user else "guest" if visit.accounts else "local",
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
            "sources_expanded": bool(error) or protection.secret,
            "sent": sent,
        }
        if (error or protection.secret) and intent not in ("metadata", "summary"):
            # The search can often answer alone, when no AI writes.
            lines = answering(question, [chunk for chunk, _score in results_ui])
            if lines:
                message["line"] = quoted(lines)
                message["sources_expanded"] = not error
        notes = [switch_note] if switch_note else []
        if chosen_files:
            notes.insert(0, _searched_only(chosen_files))
        if error:
            message["is_error"] = True
        elif notes:
            message["note"] = "\n".join(notes)
        # Only a full answer from the chosen model is worth showing again.
        good = not error and not switch_note and answer.strip() != FALLBACK_ANSWER
        # Dropped when the question was deleted while the answer was being written.
        storage.add_message(space.id, chat_id, message, question=question_id,
                            mark=mark if good else "")
    st.rerun()


if __name__ == "__main__":
    main()
