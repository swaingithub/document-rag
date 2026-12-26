import numpy as np

from language import words
from retrieval import (
    BM25Index,
    Chunk,
    dense_ranking,
    fuse_rankings,
    rerank,
    rrf_fusion,
    select_summary_chunks,
)


def make_chunks():
    return [
        Chunk("alpha beta gamma", "a.pdf", 1, 0),
        Chunk("delta epsilon zeta", "a.pdf", 2, 1),
        Chunk("eta theta iota", "b.txt", 1, 0),
        Chunk("kappa lambda mu", "b.txt", 3, 2),
    ]


def test_tokenize_normalizes_plurals():
    assert words("meals expenses policies") == ["meal", "expense", "policy"]


def test_bm25_ranks_matching_chunk_first():
    index = BM25Index.build(make_chunks())
    hits = index.search("alpha", top_k=4)
    assert hits
    assert hits[0][0].chunk_id == 0
    assert all(score > 0 for _, score in hits)


def test_bm25_no_match_returns_empty():
    index = BM25Index.build(make_chunks())
    assert index.search("xyzzy nonexistent", top_k=4) == []


def test_rrf_rewards_chunks_found_by_multiple_queries():
    chunks = [
        Chunk("alpha only", "a.pdf", 1, 0),
        Chunk("beta only", "a.pdf", 2, 1),
        Chunk("gamma only", "b.txt", 1, 0),
        Chunk("alpha beta gamma", "b.txt", 2, 1),
    ]
    fused = rrf_fusion(BM25Index.build(chunks), "alpha", ["beta", "gamma"])
    assert fused[0][0].filename == "b.txt"
    assert fused[0][0].chunk_id == 1


def test_reranker_prefers_exact_phrase_and_coverage():
    chunks = [
        Chunk("the optimizer uses momentum and adaptive rates", "a.txt", 1, 0),
        Chunk("Adam optimizer adaptive learning rates per parameter", "b.txt", 1, 0),
    ]
    candidates = [(chunks[0], 0.05), (chunks[1], 0.04)]
    out = rerank("Adam optimizer adaptive learning rates", candidates, 2)
    assert out[0][0].filename == "b.txt"


def test_dense_ranking_by_cosine():
    chunks = [Chunk("a", "a.txt", 1, 0), Chunk("b", "b.txt", 1, 0)]
    embeddings = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    query = np.array([0.9, 0.1], dtype=np.float32)
    ranked = dense_ranking(query, embeddings, chunks, top_k=2)
    assert ranked[0].filename == "a.txt"


def test_fuse_rankings_promotes_shared_chunk():
    a = Chunk("a", "a.txt", 1, 0)
    b = Chunk("b", "b.txt", 1, 0)
    c = Chunk("c", "c.txt", 1, 0)
    fused = fuse_rankings([[a, b], [b, c]])
    assert fused[0][0].filename == "b.txt"


def test_summary_selection_sorted_deduped_and_capped():
    chunks = [Chunk(f"chunk {i} text", "doc.txt", i + 1, 0) for i in range(10)]
    selected = select_summary_chunks(chunks)
    keys = [(c.filename, c.page, c.chunk_id) for c in selected]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))
    assert 1 in [c.page for c in selected]  # opening chunk included


def test_summary_selection_caps_total_across_many_files():
    chunks = [
        Chunk(f"text {f} {i}", f"file{f}.txt", i + 1, 0)
        for f in range(24)
        for i in range(3)
    ]
    selected = select_summary_chunks(chunks)
    assert len(selected) == 12
    keys = [(c.filename, c.page, c.chunk_id) for c in selected]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))
