"""Text from PDFs, also in scripts where the usual reader gets letters wrong."""

from __future__ import annotations

import io
import re
import threading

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
