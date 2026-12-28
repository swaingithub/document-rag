"""What a source is made of: chapters, sections, or the stories of a web page.

No single passage says how many topics a book has or what is in the news, so
searching can't answer that. The structure of the source can.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from language import words
from retrieval import Chunk

ENTRIES = 6  # a page with fewer entries is not a table of contents

# A number that stands alone ends a title: it is the page.
_TITLE = r"(?P<title>[^\W\d_](?:(?!\s\d{1,4}\s)[^\n]){2,110}?)"
_ENTRY = re.compile(rf"(?<![\d.])\d{{1,2}}\.\d{{1,2}}\.?\s+{_TITLE}[\s.·…]+\d{{1,4}}(?![\d.])")
_NAMED = re.compile(r"\b(table of contents|contents)\b", re.IGNORECASE)


@dataclass
class Chapter:
    number: int
    title: str
    page: int  # as printed in the document
    sections: list[tuple[str, str, int]] = field(default_factory=list)


@dataclass
class Contents:
    filename: str
    chapters: list[Chapter]
    chunks: list[Chunk]


def _clean(title: str) -> str:
    return re.sub(r"[\s.·…]+$", "", " ".join(title.split()))


def _chapters(text: str) -> list[Chapter]:
    chapters: list[Chapter] = []
    start, page = 0, 0
    has_sections = len(_ENTRY.findall(text)) >= ENTRIES
    for number in range(1, 100):
        # The next thing after a chapter is its first section, or else the next chapter.
        after = rf"(?=\s+{number}\.1\.?\s)" if has_sections else r"(?=\s|$)"
        pattern = re.compile(
            rf"(?<![\d.])(?:chapter\s+)?{number}[.:]?\s+{_TITLE}[\s.·…]+(?P<page>\d{{1,4}}){after}",
            re.IGNORECASE)
        found = next((m for m in pattern.finditer(text, start) if int(m["page"]) >= page), None)
        if found is None:
            break
        page, start = int(found["page"]), found.end()
        chapters.append(Chapter(number, _clean(found["title"]), page))
    for place, chapter in enumerate(chapters):
        pattern = re.compile(rf"(?<![\d.])({chapter.number}\.\d{{1,2}})\.?\s+{_TITLE}"
                             r"[\s.·…]+(?P<page>\d{1,4})(?![\d.])")
        chapter.sections = [(m[1], _clean(m["title"]), int(m["page"]))
                            for m in pattern.finditer(text)]
    return chapters


def find(chunks: list[Chunk]) -> list[Contents]:
    """The table of contents of each document that has one."""
    files: dict[str, list[Chunk]] = {}
    for chunk in chunks:
        files.setdefault(chunk.filename, []).append(chunk)
    result = []
    for filename, passages in files.items():
        passages = sorted(passages, key=lambda c: (c.page, c.chunk_id))
        kept: list[Chunk] = []
        for chunk in passages[:max(12, len(passages) // 10)]:  # it is at the front
            text = chunk.text
            entries = len(_ENTRY.findall(text))
            listed = entries >= ENTRIES or (kept and entries >= 2)
            if listed or (not kept and _NAMED.search(text[:200])):
                kept.append(chunk)
            elif kept:
                break
        if not kept:
            continue
        # Page headers and notes of the publisher stand between the entries.
        text = " ".join(re.sub(r"\b([ivxl]+ )?contents( [ivxl]+)?\b", " ", c.text,
                               flags=re.IGNORECASE) for c in kept)
        chapters = _chapters(text)
        if len(chapters) >= 2:
            result.append(Contents(filename, chapters, kept))
    return result


@dataclass
class Sections:
    """Where each chapter and section begins, and which one a passage is in.

    A question about "vector spaces" should read the page that introduces them,
    not only pages that use the words most. And an AI should know that a
    passage is about "Gradient Descent" when its sentences don't say so.
    """

    starts: dict[int, tuple[frozenset[str], str]]  # {place: (words of the title, file)}
    titles: list[str]  # for each passage, "" when it is in none


def sections(chunks: list[Chunk]) -> Sections:
    result = Sections({}, [chunk.section for chunk in chunks])
    for contents in find(chunks):
        names: dict[str, tuple[str, int]] = {}
        chapters: dict[str, str] = {}
        for chapter in contents.chapters:
            chapters[str(chapter.number)] = chapter.title
            names[str(chapter.number)] = (chapter.title, chapter.page)
            names.update({number: (title, page) for number, title, page in chapter.sections})
        waiting = dict(names)
        front = {(c.page, c.chunk_id) for c in contents.chunks}
        last = max(chunk.page for chunk in chunks if chunk.filename == contents.filename)
        whole = last >= contents.chapters[-1].page  # else it is only a part of the book
        places = sorted((place for place, chunk in enumerate(chunks)
                         if chunk.filename == contents.filename
                         and (chunk.page, chunk.chunk_id) not in front),
                        key=lambda place: (chunks[place].page, chunks[place].chunk_id))
        current = ""
        for place in places:
            chunk = chunks[place]
            text = chunk.text.lower().replace("- ", "")  # words that were cut at a line's end
            for found in re.finditer(r"(?<![\d.])(\d{1,2}(?:\.\d{1,2})?)\s+", text):
                number = found[1]
                title, page = waiting.get(number, ("", 0))
                here = chunk.page >= page or not whole
                if title and here and text.startswith(title.lower(), found.end()):
                    del waiting[number]
                    result.starts.setdefault(place, (frozenset(words(title)), chunk.filename))
                    chapter = chapters[number.split(".")[0]]
                    current = f"{number} {title}" + (
                        f" (chapter {chapter})" if "." in number else "")
            result.titles[place] = current
    return result


@dataclass
class Headline:
    title: str
    text: str
    chunk: Chunk


@dataclass
class Page:
    filename: str
    items: list[Headline]


def headlines(chunks: list[Chunk]) -> list[Page]:
    """The stories on web pages that list them, such as the front page of a newspaper."""
    pages: dict[str, dict[str, Headline]] = {}
    for chunk in chunks:
        title = " ".join(chunk.section.split())
        if not chunk.url or len(title.split()) < 4 or chunk.chunk_id:
            continue
        text = chunk.text
        if text.startswith(chunk.section):
            text = text[len(chunk.section):]
        # Only whole sentences: after them come the author and buttons.
        end = max((m.end() for m in re.finditer(r"[.!?।]['\"’”]?(?=\s|$)", text)), default=0)
        text = " ".join(text[:end].split())
        if len(text) > 260:
            text = text[:260].rsplit(" ", 1)[0] + " …"
        pages.setdefault(chunk.url, {}).setdefault(title.lower(), Headline(title, text, chunk))
    return [Page(next(iter(items.values())).chunk.filename, list(items.values()))
            for items in pages.values() if len(items) >= 5]


@dataclass
class Structure:
    """The parts of one source, for an AI to answer with, or to show as they are."""

    filename: str
    page: int
    count: str  # "12 chapters with 81 sections"
    parts: list[tuple[str, str]]  # (title, what it says or contains)
    read: str = ""  # the day a web page was read


def structures(chunks: list[Chunk], read: dict[str, str]) -> list[Structure]:
    """Every source that has a structure of its own. ``read``: the day each was added."""
    found = []
    for contents in find(chunks):
        inner = sum(len(chapter.sections) for chapter in contents.chapters)
        found.append(Structure(
            contents.filename, contents.chunks[0].page,
            f"{len(contents.chapters)} chapters" + (f" with {inner} sections" if inner else ""),
            [(f"{c.number}. {c.title} (page {c.page})", "; ".join(t for _n, t, _p in c.sections))
             for c in contents.chapters]))
    for page in headlines(chunks):
        found.append(Structure(
            page.filename, page.items[0].chunk.page, f"{len(page.items)} headlines",
            [(item.title, item.text) for item in page.items], read.get(page.filename, "")))
    return found


def as_passages(found: list[Structure], room: int = 5_500, piece: int = 1_500) -> list[Chunk]:
    """The structures as text for an AI, in at most about ``room`` bytes together.

    When there is too much, first what the parts say is left out, then the last parts.
    """
    passages: list[Chunk] = []
    for source in found:
        share = room // len(found)
        head = (f"Read on: {source.read}\n" if source.read else "") + f"Parts: {source.count}"
        full = [f"- {title}: {text}" if text else f"- {title}" for title, text in source.parts]
        plain = [f"- {title}" for title, _text in source.parts]
        size = lambda lines: sum(len(line.encode()) + 1 for line in lines)  # noqa: E731
        lines = list(plain)
        for number, line in enumerate(full):  # the first parts say more, as far as it fits
            if size(lines) + len(line.encode()) - len(plain[number].encode()) > share:
                break
            lines[number] = line
        while len(lines) > 3 and size(lines) > share:
            lines.pop()
        if len(lines) < len(source.parts):
            lines.append(f"(and {len(source.parts) - len(lines)} more)")
        texts = [head]
        for line in lines:
            if len(texts[-1]) + len(line) > piece:
                texts.append("")
            texts[-1] = f"{texts[-1]}\n{line}".strip()
        passages += [Chunk(text, source.filename, source.page, number)
                     for number, text in enumerate(texts)]
    return passages


def counts(found: list[Structure]) -> str:
    """What the app knows for certain about each source, in one line."""
    return "\n\n".join(
        f"**{source.filename}** has **{source.count}**"
        + (f", as it was on {source.read}" if source.read else "")
        + f" [{source.filename}, Page {source.page}]." for source in found[:5])


def as_answer(found: list[Structure]) -> str:
    """The structures as they are, for when no AI may or can write an answer."""
    return "\n\n".join(
        f"{counts([source])}\n\n"
        + "\n".join(f"- **{title}**" + (f": {text}" if text else "") for title, text in source.parts)
        for source in found)
