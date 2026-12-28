"""Local lexical retrieval: chunk model, Okapi BM25 and RRF fusion."""

from __future__ import annotations

from array import array
from collections import Counter, deque
from dataclasses import dataclass

import numpy as np

from language import document_terms, scripts_in, squeeze, word_terms, words


BM25_K1 = 1.5

BM25_B = 0.75

TOP_K = 4

BM25_TOP_K = 8

RRF_K = 60

FUSED_TOP_K = 4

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

    def search(self, query: str, top_k: int = TOP_K) -> list[tuple[Chunk, float]]:
        scores = self.scores(query)
        ranked = np.argsort(-scores)[:top_k]
        return [
            (self.chunks[i], float(scores[i]))
            for i in ranked
            if scores[i] > 0
        ]

def fuse_rankings(
    rankings: list[list[Chunk]],
    rrf_k: int = RRF_K,
    top_k: int = FUSED_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Reciprocal Rank Fusion over any number of ranked chunk lists."""
    chunk_scores: dict[tuple[str, int, int], tuple[Chunk, float]] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = (chunk.filename, chunk.page, chunk.chunk_id)
            rrf = 1.0 / (rrf_k + rank)
            if key not in chunk_scores:
                chunk_scores[key] = (chunk, rrf)
            else:
                _, existing = chunk_scores[key]
                chunk_scores[key] = (chunk, existing + rrf)
    fused = sorted(chunk_scores.values(), key=lambda x: x[1], reverse=True)
    return fused[:top_k]


def rrf_fusion(
    index: BM25Index,
    standalone_query: str,
    query_variants: list[str],
    top_k_per_query: int = BM25_TOP_K,
    rrf_k: int = RRF_K,
    fused_top_k: int = FUSED_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Run BM25 on the standalone query and each variant, fuse with RRF."""
    queries = [standalone_query] + [v for v in query_variants if v and v != standalone_query]
    rankings = [
        [chunk for chunk, _score in index.search(q, top_k=top_k_per_query)]
        for q in queries
    ]
    return fuse_rankings(rankings, rrf_k=rrf_k, top_k=fused_top_k)


def dense_ranking(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunks: list[Chunk],
    top_k: int = BM25_TOP_K,
) -> list[Chunk]:
    """Cosine-similarity ranking for hybrid retrieval (embeddings are optional)."""
    if (
        chunk_embeddings is None
        or len(chunk_embeddings) != len(chunks)
        or len(chunks) == 0
    ):
        return []
    query = np.asarray(query_embedding, dtype=np.float32)
    matrix = np.asarray(chunk_embeddings, dtype=np.float32)
    query_norm = np.linalg.norm(query) or 1.0
    matrix_norms = np.linalg.norm(matrix, axis=1, keepdims=True) + 1e-9
    sims = (matrix / matrix_norms) @ (query / query_norm)
    order = np.argsort(-sims)[:top_k]
    return [chunks[int(i)] for i in order if sims[i] > 0]

def rerank(
    query: str,
    candidates: list[tuple[Chunk, float]],
    top_k: int = FUSED_TOP_K,
) -> list[tuple[Chunk, float]]:
    """Lexical reranker: boosts exact phrases, term coverage and title matches.

    It is model-free, so it adds accuracy at negligible cost and works offline.
    """
    query_terms = set(words(query))
    phrase = " ".join(squeeze(query).split())
    if not query_terms or not candidates:
        return candidates[:top_k]

    reranked: list[tuple[Chunk, float]] = []
    for chunk, base in candidates:
        text = squeeze(chunk.text)
        title = squeeze(f"{chunk.section} {chunk.filename}")
        coverage = sum(1 for term in query_terms if term in text) / len(query_terms)
        title_hits = sum(1 for term in query_terms if term in title) / len(query_terms)
        exact = 1.0 if len(phrase) > 3 and phrase in text else 0.0
        boost = 1 + 0.5 * coverage + 0.25 * title_hits + 1.0 * exact
        reranked.append((chunk, base * boost))

    reranked.sort(key=lambda item: item[1], reverse=True)
    return reranked[:top_k]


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
