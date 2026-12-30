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


_HEADING = r"(?:(?:section|article|clause|chapter|§)\s*{n}\s*[.:)]?|{n}[.)])\s+(?=[^\W\d_])"
_MARKED = re.compile(r"(?<!\S)#{1,6}\s+(?=\S)")  # "## Deposit"
SECTION = 150  # letters: with less on average, it is a list and not sections
TITLE = 6  # words at the start of a section that can be its title
LONG = 300  # passages: a longer document is not looked through for its headings


def _joined(passages: list[Chunk]) -> tuple[str, list[tuple[int, Chunk]]]:
    """One text of passages that overlap, and where each of them begins."""
    text, starts = "", []
    for chunk in passages:
        begin = chunk.text[:50]
        at = text.rfind(begin, max(0, len(text) - 1_200)) if len(begin) == 50 else -1
        if at >= 0 and chunk.text.startswith(text[at:]):
            starts.append((at, chunk))
            text = text[:at] + chunk.text
        else:
            text += "\n" if text else ""
            starts.append((len(text), chunk))
            text += chunk.text
    return text, starts


def _breaks(text: str) -> list[int]:
    """Where the sections of a text begin: those with # or numbered 1, 2, 3 ..."""
    marked = [found.start() for found in _MARKED.finditer(text)]
    if len(marked) >= 3:
        return marked
    places, at = [], 0
    for number in range(1, 100):
        # A number after a sentence. "Rose Garden Road 12." is none, as 11 comes first.
        found = next((m for m in re.finditer(
            r"(?<!\S)" + _HEADING.format(n=number), text[at:], re.IGNORECASE)
            if not text[at + m.end()].islower()
            and (number == 1 or text[:at + m.start()].rstrip()[-1:] in ".!?।:;)")), None)
        if found is None:
            break
        places.append(at + found.start())
        at += found.end()
    size = (len(text) - places[0]) / len(places) if places else 0
    return places if len(places) >= 3 and size >= SECTION else []


def section_about(fit, found: list[tuple[Chunk, float]], chunks: list[Chunk],
                  longest: int) -> list[tuple[Chunk, float]]:
    """The whole section whose title fits what is asked about, best says ``fit``.

    Its sentences often say "it" and not the word, so searching finds only one
    of them. A page that was in one piece before comes back in one piece.
    """
    for filename in dict.fromkeys(
            chunk.filename for chunk, _score in sorted(found, key=lambda item: -item[1])):
        passages = sorted((c for c in chunks if c.filename == filename),
                          key=lambda c: (c.page, c.chunk_id))
        if len(passages) > LONG:
            continue
        text, starts = _joined(passages)
        places = _breaks(text)
        fitting = [(fit(" ".join(text[begin:begin + 200].split()[:TITLE + 1])), begin, end)
                   for begin, end in zip(places, [*places[1:], len(text)])]
        score, begin, end = max(fitting, key=lambda item: item[0], default=(0, 0, 0))
        if score:
            end = min(end, begin + longest)
            pieces = []
            for (at, chunk), after in zip(starts, [*(at for at, _c in starts[1:]), len(text)]):
                part = text[max(begin, at):min(end, after)].strip()
                if part and max(begin, at) < min(end, after):
                    pieces.append((Chunk(part, chunk.filename, chunk.page, chunk.chunk_id,
                                         chunk.url, chunk.section), 1.0))
            return pieces
    return []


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
    # A page with stories has little else; a manual has some long titles too.
    titles: dict[str, set[str]] = {}
    for chunk in chunks:
        if chunk.url:
            titles.setdefault(chunk.url, set()).add(" ".join(chunk.section.split()).lower())
    return [Page(next(iter(items.values())).chunk.filename, list(items.values()))
            for url, items in pages.items() if len(items) >= max(5, len(titles[url]) / 2)]


def named(question: str, subjects: list[str], chunks: list[Chunk]) -> list[Chunk]:
    """The documents a question names, such as "the JavaScript Guide", or all of them."""
    names = {chunk.filename for chunk in chunks}
    whole = {name: set(words(re.sub(r"\.\w{2,5}$", "", name))) for name in names}
    # What a page is called, without its site: "Guide - Manual | Site".
    own = {name: set(words(re.split(r"\s[-|–—·]\s|\.\w{2,5}$", name)[0])) for name in names}
    asked = set(words(question))
    about = {term for word in subjects for term in words(word)}
    longest = max((len(own[name]) for name in names if own[name] and own[name] <= asked), default=0)
    for hits, says in (
        ([n for n in names if own[n] <= asked and len(own[n]) == longest > 0], None),
        ([n for n in names if about <= whole[n]] if about else [], about),
    ):
        says = says or (own[hits[0]] if hits else set())
        # A word that is in many names doesn't choose one of them.
        if hits and sum(says <= whole[name] for name in names) <= max(3, len(names) / 4):
            return [chunk for chunk in chunks if chunk.filename in hits]
    return chunks


def headings(chunks: list[Chunk], everywhere: list[Chunk]) -> list[Structure]:
    """The sections of web pages. Those that many pages of a site have, such as
    "See also", say nothing about one of them."""
    pages: dict[str, set[str]] = {}
    for chunk in everywhere:
        if chunk.url and chunk.section:
            pages.setdefault(" ".join(chunk.section.split()), set()).add(chunk.url)
    found: dict[str, dict[str, Chunk]] = {}
    for chunk in chunks:
        title = " ".join(chunk.section.split())
        if chunk.url and title and len(pages[title]) < 3 and not chunk.filename.startswith(title):
            found.setdefault(chunk.filename, {}).setdefault(title, chunk)
    result = []
    for name, parts in found.items():
        if len(parts) >= 3:
            says = [(title, _shortened(_after(title, chunk.text))) for title, chunk in parts.items()]
            result.append(Structure(name, next(iter(parts.values())).page,
                                    f"{len(parts)} sections", says))
    return result


def _after(title: str, text: str) -> str:
    """The text without its title, which web pages often have twice at the start."""
    text = " ".join(text.split())
    while 0 <= (at := text.find(title)) < 30 and len(text) > at + len(title) + 10:
        text = text[at + len(title):].strip()
    return text


def _shortened(text: str, longest: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= longest else text[:longest].rsplit(" ", 1)[0] + " …"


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
