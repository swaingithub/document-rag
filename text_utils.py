"""Pure text helpers: citation styling and LaTeX normalization.

Kept free of Streamlit so they can be unit-tested and reused.
"""

from __future__ import annotations

import re
from urllib.parse import urlsplit, urlunsplit

FALLBACK_ANSWER = "I could not find the answer to that in the uploaded documents."

CITATION_RE = re.compile(r"\[([^\[\]]+),\s*Page\s*(\d+)\]")


# Only real Markdown code: a loose match would let tags through unescaped.
_CODE_RE = re.compile(
    r"(^ {0,3}```[^`\n]*\n.*?(?:^ {0,3}```|\Z)|(?<![`\\])`[^`\n]+`(?!`))",
    re.DOTALL | re.MULTILINE,
)
_TAG_START_RE = re.compile(r"<(?=[A-Za-z/!?])")
_MATH_RE = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$", re.DOTALL)


def neutralize_markup(text: str) -> str:
    """Make HTML and remote images in a model answer inert.

    Answers are rendered with HTML enabled (for citation pills). A document
    could tell the model to emit an image whose URL leaks other documents, so
    images become plain links and tags are shown as text. Code is left alone.
    """
    parts = _CODE_RE.split(text)
    for i in range(0, len(parts), 2):
        # "a<b" in a formula: a space also stops it being a tag, and keeps KaTeX happy.
        parts[i] = _MATH_RE.sub(lambda m: _TAG_START_RE.sub("< ", m.group(0)), parts[i])
        parts[i] = _TAG_START_RE.sub("&lt;", parts[i])
        parts[i] = re.sub(r"!\[", "[", parts[i])
    return "".join(parts)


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
    cited = ""  # the same file again is only a page number
    text = neutralize_markup(text)

    def _keep(match: re.Match) -> str:
        nonlocal cited
        file = match.group(1).strip()
        name = "" if file == cited else re.sub(r"\.[A-Za-z0-9]{2,5}$", "", file) + ", "
        cited = file
        citations.append(f'<span class="cite-pill">{name}p. {match.group(2)}</span>')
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


# What advertising and newsletters add to an address, to follow who clicked.
_TRACKING = re.compile(
    r"^(utm_\w+|gad_\w+|mc_\w+|gclid|gclsrc|dclid|gbraid|wbraid|fbclid|msclkid|igshid|yclid"
    r"|twclid|ttclid|_ga|_gl)$", re.IGNORECASE)


def clean_url(url: str) -> str:
    """The address without tracking codes. They say nothing about the page."""
    if "?" not in url:
        return url
    parts = urlsplit(url)
    kept = [pair for pair in parts.query.split("&")
            if pair and not _TRACKING.match(pair.split("=", 1)[0])]
    return urlunsplit(parts._replace(query="&".join(kept)))


def short_url(url: str, longest: int = 60) -> str:
    """For people to read: where a page is, without the technical parts."""
    parts = urlsplit(clean_url(url))
    shown = (parts.netloc.removeprefix("www.") + parts.path).rstrip("/")
    return shown if len(shown) <= longest else shown[: longest - 1] + "…"
