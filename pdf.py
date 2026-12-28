"""Text from PDFs, also in scripts where the usual reader gets letters wrong."""

from __future__ import annotations

import gc
import io
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

from pypdf import PdfReader

from language import script_of

# PDFium (the PDF engine of Chrome) must not be used by two threads at once.
_pdfium_lock = threading.Lock()

# Fonts from before Unicode: they draw Hindi or Odia, but the text underneath
# is unrelated English letters.
_OLD_FONTS = re.compile(
    r"kruti|devlys|chanakya|shusha|akruti|shree-?(dev|ori|lipi)|srilipi|walkman|aps-|"
    r"bijoy|sutonny|priti|himalb|agra(thin)?$|dvb?-?tt|4cgandhi|narad|sambad",
    re.IGNORECASE,
)

OLD_FONTS = _OLD_FONTS.pattern  # for the browser, which leaves such files to the server

OLD_FONT_MESSAGE = (
    "is written with an old font ({font}) that isn't real {what} text, so it can't be searched. "
    "Save it again with a Unicode font such as Nirmala UI or Mangal, or convert it to Unicode"
)


def old_font_problem(fonts: list[str], text: str) -> str | None:
    """A message when the letters under an old font can't be read."""
    font = next((f for f in fonts if f and _OLD_FONTS.search(f)), None)
    if font is None:
        return None
    letters = [script_of(c) for c in text]
    if sum(s not in ("", "LATIN") for s in letters) > 0.3 * max(1, sum(map(bool, letters))):
        return None  # the font is there, but the text is real
    return OLD_FONT_MESSAGE.format(font=font.split("+")[-1], what="Hindi or Odia")


def _needs_pdfium(text: str) -> bool:
    letters = [script_of(c) for c in text]
    other = sum(1 for s in letters if s not in ("", "LATIN", "GREEK", "COMBINING"))
    return other > 0.05 * max(1, sum(map(bool, letters)))


def _pdfium_pages(data: bytes) -> list[str]:
    import pypdfium2 as pdfium

    pages = []
    with _pdfium_lock:
        document = pdfium.PdfDocument(data)
        try:
            for page in document:
                text_page = page.get_textpage()
                try:
                    text = text_page.get_text_bounded()
                    if _needs_pdfium(text):
                        text = _without_false_gaps(text_page)
                    pages.append(text)
                finally:
                    text_page.close()
                    page.close()
        finally:
            document.close()
    return pages


def _without_false_gaps(text_page) -> str:
    """The text, leaving out spaces PDFium guessed where letters nearly touch."""
    import pypdfium2.raw as raw

    kept = []
    count = text_page.count_chars()
    for i in range(count):
        char = chr(raw.FPDFText_GetUnicode(text_page.raw, i))
        if char == " " and 0 < i < count - 1 and raw.FPDFText_IsGenerated(text_page.raw, i) == 1:
            left = text_page.get_charbox(i - 1, loose=True)
            right = text_page.get_charbox(i + 1, loose=True)
            height = max(left[3] - left[1], 1.0)
            if abs(left[1] - right[1]) < height / 2 and right[0] - left[2] < 0.15 * height:
                continue
        if char not in "\x00\x02\ufffe\ufeff":
            kept.append(char)
    return "".join(kept)


def _fonts(page) -> list[str]:
    try:
        fonts = page["/Resources"]["/Font"].get_object()
        return [str(fonts[name].get_object().get("/BaseFont", ""))[1:] for name in fonts]
    except Exception:
        return []


def read_pdf(data: bytes) -> list[tuple[int, str]]:
    """(page number, text) of each page."""
    fonts: list[list[str]] = []
    usual: list[str] | None = []
    failure: Exception | None = None
    try:
        for page in PdfReader(io.BytesIO(data)).pages:
            usual.append(page.extract_text() or "")
            fonts.append(_fonts(page))
    except Exception as exc:
        usual, failure = None, exc
    try:
        better = _pdfium_pages(data)
    except Exception:
        if failure is not None:
            raise failure from None
        better = None
    return _best_of(usual, fonts, better)


def _best_of(usual: list[str] | None, fonts: list[list[str]], better: list[str] | None
             ) -> list[tuple[int, str]]:
    """Choose between what the two readers found on each page. One may be missing."""
    if usual is None:
        pages = better
    elif better is None or len(better) != len(usual):
        pages = usual
    else:
        # English stays with the usual reader, whose results are known to be good.
        pages = [b if _needs_pdfium(b) or not u.strip() else u for u, b in zip(usual, better)]

    problems = [old_font_problem(f, t) for f, t in zip(fonts, pages)]
    if problems and sum(map(bool, problems)) > len(pages) / 2:
        raise ValueError(next(filter(None, problems)))
    return [
        (number, "" if number <= len(problems) and problems[number - 1] else text)
        for number, text in enumerate(pages, start=1)
    ]


# ---------------------------------------------------------------------------
# Uploads: the same text, with little memory
# ---------------------------------------------------------------------------

ALONE_BYTES = 1_000_000  # larger ones are read in processes of their own
_PAGES_EACH = 25
_one_reader = threading.Lock()  # a small server has no memory for two at once


def read_upload(data: bytes, seconds: float = 300) -> list[tuple[int, str]]:
    """``read_pdf`` for a small server. Nothing is written to the disk.

    The two readers run one after the other, each in a process that gives all
    its memory back. If memory runs out, only that process ends.
    """
    if len(data) <= ALONE_BYTES:
        return read_pdf(data)
    with _one_reader:
        better = _ask_reader("pdfium", data, seconds)
        usual = _ask_reader("pypdf", data, seconds)
    if "pages" not in usual and "pages" not in better:
        raise ValueError(usual.get("error") or better.get("error") or
                         "could not be read: the file is damaged, or too large for this server")
    return _best_of(usual.get("pages"), usual.get("fonts", []), better.get("pages"))


def _ask_reader(name: str, data: bytes, seconds: float) -> dict:
    try:
        done = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), name], input=data,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=seconds,
        )
        return json.loads(done.stdout) if done.returncode == 0 else {}
    except (subprocess.TimeoutExpired, ValueError):
        return {}


def _read_few_at_once(name: str, data: bytes) -> dict:
    """In the process of a reader. Opening the file again lets go of its pictures."""
    pages, fonts, count = [], [], None
    while count is None or len(pages) < count:
        if name == "pdfium":
            some, count = _pdfium_some(data, len(pages), _PAGES_EACH)
            pages += some
            continue
        reader = PdfReader(io.BytesIO(data)).pages
        count = len(reader)
        for number in range(len(pages), min(count, len(pages) + _PAGES_EACH)):
            page = reader[number]
            pages.append(page.extract_text() or "")
            fonts.append(_fonts(page))
        del reader
        gc.collect()
    return {"pages": pages, "fonts": fonts}


def _pdfium_some(data: bytes, start: int, many: int) -> tuple[list[str], int]:
    import pypdfium2 as pdfium

    document = pdfium.PdfDocument(data)
    try:
        pages, count = [], len(document)
        for number in range(start, min(count, start + many)):
            page = document[number]
            text_page = page.get_textpage()
            text = text_page.get_text_bounded()
            pages.append(_without_false_gaps(text_page) if _needs_pdfium(text) else text)
            text_page.close()
            page.close()
        return pages, count
    finally:
        document.close()


def _reader(name: str) -> None:
    """Runs in a process of its own: the file comes in, the text goes out."""
    _stop_me_first()
    try:
        result = _read_few_at_once(name, sys.stdin.buffer.read())
    except Exception as exc:
        result = {"error": str(exc)[:300] or type(exc).__name__}
    sys.stdout.write(json.dumps(result))


def _stop_me_first() -> None:
    try:  # when memory runs out, Linux should stop this process and not the app
        Path("/proc/self/oom_score_adj").write_text("1000")
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Large files
# ---------------------------------------------------------------------------

SMALL_BYTES = 10_000_000
MAX_PAGES = 5000
PAGES_AT_ONCE = 50


def _read_large(path: Path, on_page) -> list[tuple[int, str]]:
    """Page by page from the disk, so memory stays small however big the file is."""
    import pypdfium2 as pdfium

    pages, count = [], None
    while count is None or len(pages) < count:
        # PDFium keeps every picture it has met. Opening the file again now
        # and then lets go of them.
        document = pdfium.PdfDocument(path)
        try:
            count = len(document)
            if count > MAX_PAGES:
                raise ValueError(f"has {count:,} pages; the app reads at most {MAX_PAGES:,}")
            for number in range(len(pages), min(count, len(pages) + PAGES_AT_ONCE)):
                page = document[number]
                text_page = page.get_textpage()
                text = text_page.get_text_bounded()
                if _needs_pdfium(text):
                    text = _without_false_gaps(text_page)
                pages.append((number + 1, text))
                text_page.close()
                page.close()
                on_page(number + 1, count)
        finally:
            document.close()
    with path.open("rb") as file:
        first = PdfReader(file).pages
        for i in range(min(3, len(pages))):
            problem = old_font_problem(_fonts(first[i]), pages[i][1])
            if problem:
                raise ValueError(problem)
    return pages


def _child(source: str, target: str) -> None:
    """Runs in a process of its own; tells its parent how far it is."""
    _stop_me_first()
    path = Path(source)
    try:
        if path.stat().st_size <= SMALL_BYTES:
            pages = read_pdf(path.read_bytes())
        else:
            pages = _read_large(path, lambda n, of: print(f"page {n} {of}", flush=True))
        result = {"pages": pages}
    except Exception as exc:
        result = {"error": str(exc)[:300] or type(exc).__name__}
    Path(target).write_text(json.dumps(result), encoding="utf-8")


def read_pdf_apart(path: Path, on_page=lambda _n, _of: None, seconds: float = 600
                   ) -> list[tuple[int, str]]:
    """Read a PDF in a process of its own.

    The memory it needs is returned when it ends, and a file that crashes the
    reader can't take the app down with it.
    """
    target = path.with_suffix(".json")
    child = subprocess.Popen(
        [sys.executable, str(Path(__file__).resolve()), str(path), str(target)],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    timer = threading.Timer(seconds, child.kill)
    timer.start()
    shown = 0.0
    try:
        for line in child.stdout:
            if line.startswith("page ") and time.monotonic() - shown > 0.5:
                shown = time.monotonic()
                _word, number, of = line.split()
                on_page(int(number), int(of))
        child.wait()
    finally:
        timer.cancel()
        if child.poll() is None:  # the visitor closed the page
            child.kill()
            child.wait()
        child.stdout.close()
    if child.returncode or not target.exists():
        raise ValueError("could not be read: the file is damaged, or too large for this server")
    result = json.loads(target.read_text(encoding="utf-8"))
    if "error" in result:
        raise ValueError(result["error"])
    return [(number, text) for number, text in result["pages"]]


if __name__ == "__main__":
    _reader(sys.argv[1]) if len(sys.argv) == 2 else _child(sys.argv[1], sys.argv[2])
