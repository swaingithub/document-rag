from types import SimpleNamespace

import numpy as np

from language import words
from retrieval import (
    BM25Index,
    Chunk,
    dense_closeness,
    focus,
    gather,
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


def test_passages_with_all_queries_come_first():
    chunks = [
        Chunk("alpha only", "a.pdf", 1, 0),
        Chunk("beta only", "a.pdf", 2, 1),
        Chunk("gamma only", "b.txt", 1, 0),
        Chunk("alpha beta gamma", "b.txt", 2, 1),
    ]
    fused = gather(BM25Index.build(chunks), ["alpha", "beta", "gamma"])
    assert fused[0][0].filename == "b.txt"
    assert fused[0][0].chunk_id == 1


def test_the_search_prefers_exact_phrase_and_coverage():
    chunks = [
        Chunk("the optimizer uses momentum and adaptive rates", "a.txt", 1, 0),
        Chunk("Adam optimizer adaptive learning rates per parameter", "b.txt", 1, 0),
    ]
    out = gather(BM25Index.build(chunks), ["Adam optimizer adaptive learning rates"], top_k=2)
    assert out[0][0].filename == "b.txt"


def test_closeness_of_vectors():
    close = dense_closeness(np.array([0.9, 0.1], dtype=np.float32),
                            np.array([[1, 0], [0, 1], [0, 0.5]], dtype=np.float32))
    assert close.argmax() == 0 and abs(close.mean()) < 1e-6


def test_passages_found_by_meaning_are_added():
    chunks = [Chunk("holiday rules", "a.txt", 1), Chunk("paid leave", "b.txt", 1),
              Chunk("parking", "c.txt", 1)]
    index = BM25Index.build(chunks)
    assert [c.filename for c, _s in gather(index, ["holiday"])] == ["a.txt"]
    found = gather(index, ["holiday"], np.array([0.2, 1.3, -1.5]))
    assert [c.filename for c, _s in found] == ["a.txt", "b.txt"]
    assert gather(index, ["", "  "]) == [] and gather(BM25Index.build([]), ["x"]) == []


def test_a_named_section_is_read_from_its_start():
    filler = "norms and spaces and vectors " * 5
    chunks = [Chunk(f"{filler} vector spaces vector spaces", "b.pdf", page) for page in range(1, 9)]
    chunks[4] = Chunk("2.4 Vector Spaces So far we looked at systems of equations.", "b.pdf", 5)
    index = BM25Index.build(chunks)
    headings = SimpleNamespace(starts={4: (frozenset(words("vector spaces")), "b.pdf")},
                               titles=["", "", "", ""] + ["2.4 Vector Spaces"] * 4)
    first = gather(index, ["Explain vector spaces"], None, headings)[0][0]
    assert (first.page, first.section) == (5, "2.4 Vector Spaces")
    # Not when the question is about something else.
    assert gather(index, ["norms"], None, headings)[0][0].page != 5


def test_only_the_best_sentences_of_many_passages_are_kept():
    filler = " ".join(f"Sentence {n} is about chairs, tables and lamps." for n in range(60))
    chunks = [Chunk(f"{filler} {filler}", "a.txt", page) for page in range(1, 8)]
    chunks[5] = Chunk(f"{filler} In general notice matters. The notice period is 60 days. It starts "
                      f"on the first of the month. {filler}", "a.txt", 6, 3, "https://x", "Rules")
    question = "How long is the notice period?"
    kept = focus(question, gather(BM25Index.build(chunks), [question, "chairs"]), 600)
    best = next(c for c, _s in kept if c.page == 6)
    assert ("In general notice matters. The notice period is 60 days. It starts on the first of "
            "the month." in best.text)  # with its neighbours
    assert (best.chunk_id, best.url, best.section) == (3, "https://x", "Rules")
    assert sum(len(c.text) for c, _s in kept) < 700
    assert focus(question, [(chunks[0], 1.0)], 99_999) == [(chunks[0], 1.0)]


def test_what_stands_on_every_page_is_left_out():
    found = [(Chunk(f"Notice rule number {word} says something. Draft (2024-01-{n}) of the book. "
                    f"More about {word}.", "a.pdf", n), 1.0)
             for n, word in enumerate(("red", "green", "blue", "black", "white"), start=10)]
    text = " ".join(chunk.text for chunk, _score in focus("notice draft", found, 300))
    assert "Notice rule" in text and "Draft" not in text


def test_text_without_letters_is_left_out():
    found = [(Chunk("Notice is 60 days. ... --- ... . " + "Words here. " * 40, "a.txt", 1), 1.0)]
    assert "---" not in focus("notice", found, 100)[0][0].text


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


def test_a_section_number_stays_with_its_line():
    from retrieval import _lines
    assert _lines("Rose Garden Road 12. 3. Deposit The tenant pays it. 4. Repairs The owner pays.") == [
        "Rose Garden Road 12.", "3. Deposit The tenant pays it.", "4. Repairs The owner pays."]
