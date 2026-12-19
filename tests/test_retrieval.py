import app
from app import BM25Index, Chunk, rrf_fusion, select_summary_chunks


def make_chunks():
    return [
        Chunk("alpha beta gamma", "a.pdf", 1, 0),
        Chunk("delta epsilon zeta", "a.pdf", 2, 1),
        Chunk("eta theta iota", "b.txt", 1, 0),
        Chunk("kappa lambda mu", "b.txt", 3, 2),
    ]


def test_tokenize_normalizes_plurals():
    assert app.tokenize("meals expenses policies") == ["meal", "expense", "policy"]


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


def test_summary_selection_sorted_deduped_and_capped():
    chunks = [Chunk(f"chunk {i} text", "doc.txt", i + 1, 0) for i in range(10)]
    selected = select_summary_chunks(chunks)
    keys = [(c.filename, c.page, c.chunk_id) for c in selected]
    assert keys == sorted(keys)
    assert len(keys) == len(set(keys))
    assert 1 in [c.page for c in selected]  # opening chunk included
