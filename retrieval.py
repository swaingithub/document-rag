"""Local search: passages, Okapi BM25, and the sentences that fit a question best."""

from __future__ import annotations

import re
from array import array
from collections import Counter, deque
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

import mind
from language import ASKING, document_terms, scripts_in, squeeze, word_terms, words


BM25_K1 = 1.5

BM25_B = 0.75

TOP_K = 4

WIDE = 40  # passages looked at for a question

PASSAGES = 24  # of those, the ones whose best sentences are used

LETTERS = 4_200  # at most this much for an AI to read; plan.py allows more for some questions

SUMMARY_MAX_CHUNKS = 12

@dataclass
class Chunk:
    text: str
    filename: str
    page: int
    chunk_id: int = 0
    url: str = ""
    section: str = ""

PART = 100_000  # entries of the index that are put in order at a time


def _small(numbers: array) -> np.ndarray:
    """The numbers in as few bytes each as the largest one needs."""
    found = np.asarray(numbers, dtype=np.int32)
    return found.astype(np.min_scalar_type(int(found.max()))) if len(found) else found


@dataclass
class BM25Index:
    """Okapi BM25 over an inverted index.

    ``vocabulary`` gives each term a number t; the documents that contain it
    are ``rows[starts[t]:starts[t + 1]]``, how often is in ``counts``. Flat
    arrays keep the many letter groups of non-English text small in memory.
    """

    chunks: list[Chunk]
    vocabulary: dict[str, int]
    starts: np.ndarray
    rows: np.ndarray
    counts: np.ndarray
    lengths: np.ndarray
    scripts: tuple[str, ...] = ()
    k1: float = BM25_K1
    b: float = BM25_B
    # Which passages begin a section, once a question needs it (see outline.py).
    headings: object | None = None
    # What the passages mean, made in the background (see meaning.py).
    meaning: object | None = None
    preparing: object | None = None

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = BM25_K1, b: float = BM25_B) -> "BM25Index":
        vocabulary: dict[str, int] = {}
        lengths = np.zeros(len(chunks), dtype=np.float64)
        parts: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        terms, rows, counts = array("i"), array("i"), array("i")
        for row, chunk in enumerate(chunks, start=1):
            found = document_terms(chunk.text)
            lengths[row - 1] = len(found)
            for term, count in Counter(found).items():
                terms.append(vocabulary.setdefault(term, len(vocabulary)))
                rows.append(row - 1)
                counts.append(count)
            if terms and (len(terms) >= PART or row == len(chunks)):
                # Bit by bit, so that a large workspace needs little memory at once.
                parts.append((_small(terms), _small(rows), _small(counts)))
                terms, rows, counts = array("i"), array("i"), array("i")
        starts = np.zeros(len(vocabulary) + 1, dtype=np.int64)
        for part_terms, _rows, _counts in parts:
            starts[1:] += np.bincount(part_terms, minlength=len(vocabulary))
        np.cumsum(starts, out=starts)
        largest = max((int(part[2].max()) for part in parts), default=0)
        all_rows = np.zeros(int(starts[-1]), dtype=np.min_scalar_type(len(chunks)))
        all_counts = np.zeros(int(starts[-1]), dtype=np.min_scalar_type(largest))
        free = starts[:-1].copy()  # where the next entry of each term goes
        while parts:
            part_terms, part_rows, part_counts = parts.popleft()
            order = np.argsort(part_terms, kind="stable")
            part_terms = part_terms[order]
            number = np.bincount(part_terms, minlength=len(vocabulary))
            first = np.cumsum(number) - number
            place = free[part_terms] + np.arange(len(part_terms)) - first[part_terms]
            all_rows[place], all_counts[place] = part_rows[order], part_counts[order]
            free += number
        sample = chunks[::max(1, len(chunks) // 200)]
        return cls(
            chunks, vocabulary, starts, all_rows, all_counts,
            lengths, scripts_in([chunk.text for chunk in sample]), k1, b,
        )

    def knows(self, word: str) -> bool:
        """Whether the documents have this word, or most of its letter groups."""
        found = [term in self.vocabulary for term in word_terms(word)]
        return found[0] or sum(found) > len(found) / 2

    def scores(self, query: str) -> np.ndarray:
        result = np.zeros(len(self.chunks), dtype=np.float64)
        if not len(self.rows):
            return result.astype(np.float32)
        longest = 1 - self.b + self.b * self.lengths / self.lengths.mean()
        for word in words(query):
            for term in word_terms(word):
                number = self.vocabulary.get(term)
                if number is None:
                    continue
                part = slice(self.starts[number], self.starts[number + 1])
                rows, tf = self.rows[part], self.counts[part]
                idf = np.log(1 + (len(self.chunks) - len(rows) + 0.5) / (len(rows) + 0.5))
                result[rows] += idf * tf * (self.k1 + 1) / (tf + self.k1 * longest[rows])
        return result.astype(np.float32)

    def ceiling(self, query: str) -> float:
        """The score of a passage that has every word of the query, very often.

        Compared to it, a score says how well the words match, and not only
        that nothing else matched better.
        """
        total = 0.0
        for word in words(query):
            for term in word_terms(word):
                number = self.vocabulary.get(term)
                having = 0 if number is None else self.starts[number + 1] - self.starts[number]
                total += np.log(1 + (len(self.chunks) - having + 0.5) / (having + 0.5))
        return max(float(total) * (self.k1 + 1), 1e-6)

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        ranked = np.argsort(-scores)[:top_k]
        return [
            (self.chunks[i], float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]

def dense_closeness(query: np.ndarray, embeddings: np.ndarray) -> np.ndarray:
    """How far each passage stands out by its meaning, in standard deviations."""
    lengths = np.linalg.norm(embeddings, axis=1) * np.linalg.norm(query)
    close = embeddings @ query / np.maximum(lengths, 1e-9)
    return (close - close.mean()) / max(float(close.std()), 1e-6)


_SENTENCE = re.compile(r"(?<=[.!?।])\s+(?=\S)|\n+")


_NUMBER = re.compile(r"[(#*]*\d{1,3}(\.\d{1,3})*[.)]*")


def _lines(text: str, longest: int = 350) -> list[str]:
    """The sentences of a text. Tables and lists have none, so those are cut."""
    lines: list[str] = []
    for sentence in _SENTENCE.split(text):
        while len(sentence) > longest:
            end = sentence.rfind(" ", longest // 2, longest)
            end = end if end > 0 else longest
            lines.append(sentence[:end])
            sentence = sentence[end:]
        lines.append(sentence)
    lines = [line.strip() for line in lines if line.strip()]
    for place in range(len(lines) - 2, -1, -1):  # "3." belongs to "Deposit ..."
        if _NUMBER.fullmatch(lines[place]):
            lines[place:place + 2] = [f"{lines[place]} {lines[place + 1]}"]
    return lines


# "Travel costs: ..." starts a topic; the sentences after it are about it too.
_TOPIC = re.compile(r"[-*#•\s]*[^.:।!?]{2,50}\**:\**\s")


def _topics(text: str, longest: int = 400) -> list[str]:
    """The sentences of a text, with those of one topic together."""
    parts: list[str] = []
    open_topic = False
    for line in _lines(text):
        starts = bool(_TOPIC.match(line))
        if open_topic and not starts and len(parts[-1]) + len(line) < longest:
            parts[-1] += " " + line
        else:
            parts.append(line)
            open_topic = starts
    return parts


def without_title(chunk: Chunk) -> str:
    """The text of a passage. The AI gets the title of its section anyway, and
    a title that fits the question must not take the place of what it says."""
    title = " ".join((chunk.section or "").split())
    text = chunk.text
    if title and text.startswith(title) and len(text) > len(title) + 20:
        return text[len(title):].strip()
    return text


def spread(found: list[tuple[Chunk, float]]) -> list[tuple[Chunk, float]]:
    """Each sentence on its own line, so that a small model doesn't mix them up."""
    return [(Chunk("\n".join(_lines(chunk.text)), chunk.filename, chunk.page, chunk.chunk_id,
                   chunk.url, chunk.section), score) for chunk, score in found]


def _section_start(found: list[tuple[Chunk, float]]) -> int | None:
    """Where the section of the best passage begins, if that was found too."""
    best = max(found, key=lambda item: item[1], default=(None, 0))[0]
    if best is None or not best.section:
        return None
    return next((n for n, (chunk, _score) in enumerate(found) if chunk.chunk_id == 0 and
                 (chunk.filename, chunk.page) == (best.filename, best.page)), None)


def best_sentences(
    query: str, found: list[tuple[Chunk, float]], letters: int = 700, share: float = 0.0,
    opening: int = 0,
) -> list[tuple[Chunk, float]]:
    """Only the sentences that match best, in their own order.

    For small models: they read slowly, and get lost in long passages. With a
    ``share``, sentences of one topic stay together, and each must match at
    least that well compared to the best one. The ``opening`` is how much of the
    beginning of the best passage is always kept when it has a title: a section
    says there what it is about, often without the words of the question.
    """
    if not share and sum(len(chunk.text) for chunk, _score in found) <= letters:
        return found
    lines = [Chunk(line, str(number), 1, place)
             for number, (chunk, _score) in enumerate(found)
             for place, line in enumerate((_topics if share else _lines)(without_title(chunk)))]
    kept: list[Chunk] = []
    used = 0
    first = _section_start(found) if opening else None
    for line in lines if first is not None else []:
        if line.filename == str(first) and used + len(line.text) <= opening:
            kept.append(line)
            used += len(line.text)
        elif line.filename == str(first):
            break
    ranked = BM25Index.build(lines).search(query, top_k=20)
    for line, score in ranked:
        if score < share * ranked[0][1]:
            break
        if any(line.text == other.text for other in kept):
            continue  # passages overlap
        if not kept or used + len(line.text) <= letters:
            kept.append(line)
            used += len(line.text)
    kept.sort(key=lambda line: (int(line.filename), line.chunk_id))
    result = []
    for number, (chunk, score) in enumerate(found):
        text = "\n".join(line.text for line in kept if line.filename == str(number))
        if text:
            result.append((Chunk(text, chunk.filename, chunk.page, chunk.chunk_id,
                                 chunk.url, chunk.section), score))
    return result or found


BY_MEANING = 5  # places kept for the best passages by meaning


def gather(
    index: BM25Index, queries: list[str], closeness: np.ndarray | None = None,
    headings=None, top_k: int = PASSAGES,
) -> list[tuple[Chunk, float]]:
    """The passages that fit a question best, the first query being the question.

    ``closeness`` says how far each passage stands out by its meaning, in
    standard deviations. ``headings`` (see outline.py) says where the
    sections begin and in which one each passage is.
    """
    queries = list(dict.fromkeys(q for q in queries if q and q.strip()))
    if not queries or not index.chunks:
        return []
    total = np.zeros(len(index.chunks), dtype=np.float32)
    for query in queries:  # each counts the same, however long it is
        total += np.minimum(index.scores(query) / index.ceiling(query), 1) / len(queries)
    asked = {term for query in queries for term in words(query)}
    phrases = [" ".join(squeeze(query).split()) for query in queries]
    for row in np.argsort(-total)[:WIDE]:
        if total[row] <= 0:
            break
        chunk = index.chunks[int(row)]
        text = squeeze(chunk.text)
        section = headings.titles[row] if headings else chunk.section
        title = squeeze(f"{section} {chunk.filename}")
        covered = sum(term in text for term in asked) / max(1, len(asked))
        named = sum(term in title for term in asked) / max(1, len(asked))
        exact = any(len(phrase) > 3 and phrase in text for phrase in phrases)
        total[row] *= 1 + 0.5 * covered + 0.25 * named + 0.5 * exact
    for row, (title, filename) in (headings.starts if headings else {}).items():
        if title and title <= asked:  # the question names this section: read its start
            for near, bonus in ((row, 1.0), (row + 1, 0.5)):
                if near < len(total) and index.chunks[near].filename == filename:
                    total[near] += bonus * min(1.0, len(title) / 2)
    best: list[int] = []
    if closeness is not None:
        total += 0.5 * np.clip(closeness / 6, 0, 1.2)
        best = [int(row) for row in np.argsort(-closeness)[:BY_MEANING] if closeness[row] > 1]
    rows = [int(row) for row in np.argsort(-total)[:top_k] if total[row] > 0]
    extra = [row for row in best if row not in rows]
    rows = rows[:max(0, top_k - len(extra))] + extra
    top = max((float(total[row]) for row in rows), default=0.0)
    found = []
    for row in rows:
        c = index.chunks[row]
        section = headings.titles[row] if headings else c.section
        found.append((Chunk(c.text, c.filename, c.page, c.chunk_id, c.url, section),
                      max(float(total[row]), 0.8 * top if row in best else 0.0)))
    return found


def _without_footers(lines: list[tuple[int, str]], passages: int) -> list[tuple[int, str]]:
    """What stands on every page, such as "Draft of 15 January", tells nothing."""
    where: dict[str, set[int]] = {}
    for place, line in lines:
        where.setdefault(re.sub(r"[\W\d]+", " ", line).strip().lower(), set()).add(place)
    often = {text for text, places in where.items()
             if len(places) >= max(3, passages / 3) and len(text) < 120}
    kept = [(place, line) for place, line in lines
            if re.sub(r"[\W\d]+", " ", line).strip().lower() not in often]
    return kept or lines


_EDGES = ".,;:!?\"'()[]।*#`"


def _fit(query: str, lines: list[str], titles: list[str], table) -> np.ndarray:
    """How well the words of each line fit those of the question, from 0 to 1.

    Each word of the question looks for the one closest to it: in the line, in
    the title of its section, or in the lines beside it. Rare words count more.
    """
    asked = {typed: found[0] for typed in (word.strip(_EDGES).lower() for word in query.split())
             if (found := words(typed))}
    if not asked:
        return np.zeros(len(lines), np.float32)
    split = lru_cache(maxsize=None)(
        lambda text: [word for word in (part.strip(_EDGES).lower() for part in text.split())
                      if words(word)])
    every = sorted({word for text in (*lines, *titles) for word in split(text)})
    if not every:
        return np.zeros(len(lines), np.float32)
    place = {word: n for n, word in enumerate(every)}
    stems = [set(words(word)) for word in every]
    close = np.clip((table.embed(list(asked)) @ table.embed(every).T - 0.2) / 0.8, 0, 0.9)
    for n, stem in enumerate(asked.values()):
        close[n, [stem in found for found in stems]] = 1

    def best(texts: list[str]) -> np.ndarray:
        nothing = np.zeros(len(asked), np.float32)
        known = {text: close[:, [place[word] for word in split(text)]].max(axis=1)
                 if split(text) else nothing for text in set(texts)}
        return np.array([known[text] for text in texts])

    own, above = best(lines), best(titles)
    beside = np.zeros_like(own)
    beside[1:] = own[:-1]
    beside[:-1] = np.maximum(beside[:-1], own[1:])
    having = (own == 1).sum(axis=0)
    worth = np.log(1 + (len(lines) - having + 0.5) / (having + 0.5))
    worth = worth * [(0.15 if stem in ASKING else 1) * (1 if count else 0.65)
                     for stem, count in zip(asked.values(), having)]
    return (worth * np.maximum(own, np.maximum(0.7 * above, 0.33 * beside))).sum(axis=1) / worth.sum()


MIND = 4  # what the search AI says counts most: it goes from 0 to about 0.7
OTHERS = 0.9  # how well a second document must fit, compared to the best one
READ = 200  # lines at most that it reads for a question, the best ones by their words


def focus(
    query: str, found: list[tuple[Chunk, float]], letters: int = LETTERS, table=None, floor: float = 0.0,
    least: int = 0, between: str = " ",
) -> list[tuple[Chunk, float]]:
    """The best sentences of many passages, instead of a few passages in full.

    A sentence counts for its own words, for those of its neighbours and for
    the passage it is in, so an explanation stays together. With a ``table``
    (see meaning.py) it also counts when it says the same in other words.
    Below the ``floor``, compared to the best sentence, nothing is sent: a
    simple question needs little, and less text means a faster, clearer answer.
    But ``least`` letters are filled first, as the best sentence can be wrong.
    ``between`` stands between two sentences: a small model mixes up the rules
    of a list less when each is on its own line.
    """
    if sum(len(chunk.text) for chunk, _score in found) <= (letters if not floor else 400):
        return found if between == " " else spread(found)
    lines = [(place, line) for place, (chunk, _score) in enumerate(found)
             for line in _lines(without_title(chunk)) if any(map(str.isalnum, line))]
    lines = _without_footers(lines, len(found))
    texts = [line for _place, line in lines]
    titles = [found[place][0].section or "" for place, _line in lines]
    best = max(score for _chunk, score in found)
    of_passage = np.array([0.6 * found[place][1] / best for place, _line in lines])
    thought = None
    if table is not None:
        close = table.embed(texts) @ table.question(query)
        close = 0.5 * np.clip((close - close.mean()) / max(close.std(), 1e-6) / 4, 0, 1)
        fit = _fit(query, texts, titles, table) + close + of_passage
        some = np.argsort(-fit)[:READ]
        thought = mind.closeness(
            query, [f"{titles[n]}: {texts[n]}" if titles[n] else texts[n] for n in some])
    if thought is not None:
        value = fit - 1  # those that it hasn't read come last
        value[some] = fit[some] + MIND * thought
        value = value.tolist()
        if floor:  # for a small AI: a rule of another document only confuses it
            top: dict[str, float] = {}
            for (place, _line), worth in zip(lines, value):
                name = found[place][0].filename
                top[name] = max(top.get(name, worth), worth)
            enough = OTHERS * max(value)
            value = [worth if top[found[place][0].filename] >= enough else -1.0
                     for (place, _line), worth in zip(lines, value)]
    else:  # by words, as for languages that the search AI doesn't know
        index = BM25Index.build([Chunk(line, "", 1) for line in texts])
        scores = np.minimum(2 * index.scores(query) / index.ceiling(query), 1)
        if table is not None:
            scores = scores + close
        value = []
        for i, (place, _line) in enumerate(lines):
            near = max((float(scores[n]) for n in (i - 1, i + 1)
                        if 0 <= n < len(lines) and lines[n][0] == place), default=0.0)
            value.append(float(scores[i]) + 0.45 * near + float(of_passage[i]))
    kept: set[int] = set()
    seen: set[str] = set()
    used = 0
    for i in sorted(range(len(lines)), key=lambda i: -value[i]):
        if value[i] < 0 and used or value[i] < floor * max(value) and used >= least:
            break
        line = lines[i][1]
        if line in seen or used + len(line) > letters:  # passages overlap
            continue
        seen.add(line)
        kept.add(i)
        used += len(line)
    result = []
    for place, (chunk, score) in enumerate(found):
        text, last = "", -1
        for i in sorted(kept):
            if lines[i][0] == place:
                if text:
                    text += between if i == last + 1 else f"{between}…{between}"
                text += lines[i][1]
                last = i
        # A crumb such as "3." says nothing, and leads small models astray.
        if len(text) >= 40 or (text and not result):
            result.append((Chunk(text, chunk.filename, chunk.page, chunk.chunk_id,
                                 chunk.url, chunk.section), score))
    return result


SURE = 0.45  # how close a line must be to answer without an AI that writes


def answering(question: str, chunks: list[Chunk], count: int = 1) -> list[tuple[str, Chunk]] | None:
    """The lines that answer a question by themselves, the best one first.

    Empty when the search AI isn't sure of any, None when it can't tell.
    """
    lines = [(line, chunk) for chunk in chunks for line in _lines(chunk.text)
             if len(line) >= 15 and not line.startswith("…")]
    close = mind.closeness(question, [
        f"{chunk.section}: {line}" if chunk.section else line for line, chunk in lines])
    if close is None:
        return None
    order = np.argsort(-close)[:count].tolist()
    return [lines[n] for n in order if close[n] >= max(SURE, 0.95 * float(close.max()))]


# "3. Deposit Before moving in, ...": in a PDF, a heading and its text run together.
_HEADING = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2})*[.)]?\s+)?[A-Z][\w-]*(?: (?:and|or|of|the|to|for|in|by|[a-z][\w-]*)){0,6} "
    r"(?=(?:The|A|An|In|On|At|If|When|Before|After|All|Each|Every|One|This|These|It|You|We|No|For|To) [a-z0-9])")


def _alone(line: str) -> str:
    """A line without the heading in front of it, and safe to show as Markdown."""
    line = line.removeprefix("… ")
    rest = _HEADING.sub("", line, count=1)
    if len(rest) >= 20:
        line = rest
    return re.sub(r"^(\d+)([.)] )", r"\1\\\2", line)  # "1. Start" is no list


def quoted(lines: list[tuple[str, Chunk]]) -> str:
    """Lines of the documents as they are shown in an answer."""
    return "\n\n".join(f"> {_alone(line)} [{chunk.filename}, Page {chunk.page}]"
                       for line, chunk in lines)


def select_summary_chunks(
    all_chunks: list[Chunk], max_total: int = SUMMARY_MAX_CHUNKS
) -> list[Chunk]:
    """First 3 chunks of each file + up to 4 evenly spaced from the remainder.

    Capped at ``max_total`` chunks (evenly spaced when many files are
    indexed) so a summary prompt stays small and generation stays fast.
    """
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
    if max_total and len(deduped) > max_total:
        indices = np.linspace(0, len(deduped) - 1, max_total).astype(int)
        picked = {int(i) for i in indices}
        deduped = [c for i, c in enumerate(deduped) if i in picked]
    return deduped
