"""Local lexical retrieval: chunk model, Okapi BM25 and RRF fusion."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np


BM25_K1 = 1.5

BM25_B = 0.75

TOP_K = 4

BM25_TOP_K = 8

RRF_K = 60

FUSED_TOP_K = 4

SUMMARY_MAX_CHUNKS = 12

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

STOPWORDS = frozenset(
    """a an and are as at be but by do does for from had has have he her his how i if
    in into is it its of on or she so than that the their them then there these they
    this to was we were what when where which who why will with you your""".split()
)

def _stem(token: str) -> str:
    """Light plural normalization so 'meals' matches 'meal' and 'policies' 'policy'."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 3 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token

def tokenize(text: str) -> list[str]:
    return [
        _stem(token)
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOPWORDS
    ]

def term_frequencies(tokens: list[str]) -> dict[str, int]:
    freqs: dict[str, int] = {}
    for token in tokens:
        freqs[token] = freqs.get(token, 0) + 1
    return freqs

@dataclass
class Chunk:
    text: str
    filename: str
    page: int
    chunk_id: int = 0
    url: str = ""
    section: str = ""

@dataclass
class BM25Index:
    chunks: list[Chunk]
    doc_tokens: list[list[str]]
    doc_freqs: list[dict[str, int]]
    idf: dict[str, float]
    avg_len: float
    k1: float = BM25_K1
    b: float = BM25_B

    @classmethod
    def build(cls, chunks: list[Chunk], k1: float = BM25_K1, b: float = BM25_B) -> "BM25Index":
        doc_tokens = [tokenize(chunk.text) for chunk in chunks]
        doc_freqs = [term_frequencies(tokens) for tokens in doc_tokens]

        n_docs = len(doc_tokens)
        doc_frequency: dict[str, int] = {}
        for freqs in doc_freqs:
            for term in freqs:
                doc_frequency[term] = doc_frequency.get(term, 0) + 1
        idf = {
            term: float(np.log(1 + (n_docs - df + 0.5) / (df + 0.5)))
            for term, df in doc_frequency.items()
        }
        avg_len = (
            float(np.mean([len(tokens) for tokens in doc_tokens])) if doc_tokens else 0.0
        )
        return cls(chunks, doc_tokens, doc_freqs, idf, avg_len, k1, b)

    def scores(self, query: str) -> np.ndarray:
        query_terms = tokenize(query)
        result = np.zeros(len(self.chunks), dtype=np.float32)
        if not query_terms or not self.chunks or self.avg_len == 0:
            return result

        for i, freqs in enumerate(self.doc_freqs):
            length = len(self.doc_tokens[i])
            score = 0.0
            for term in query_terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                idf = self.idf.get(term, 0.0)
                denominator = tf + self.k1 * (1 - self.b + self.b * length / self.avg_len)
                score += idf * (tf * (self.k1 + 1)) / denominator
            result[i] = score
        return result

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
    query_terms = set(tokenize(query))
    phrase = " ".join(query.lower().split())
    if not query_terms or not candidates:
        return candidates[:top_k]

    reranked: list[tuple[Chunk, float]] = []
    for chunk, base in candidates:
        text = chunk.text.lower()
        title = f"{chunk.section} {chunk.filename}".lower()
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
