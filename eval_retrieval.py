"""Measure retrieval quality (Hit@k and MRR) without calling an LLM.

Usage:
    python eval_retrieval.py --demo
    python eval_retrieval.py --docs ./docs --questions eval_questions.json --k 4

eval_questions.json format:
[
  {"question": "How many leave days?", "expected_file": "handbook.pdf", "expected_page": 12},
  {"question": "What is the expense limit?", "expected_file": "handbook.pdf"}
]

`expected_page` is optional. `expected_file` matches the `filename` metadata
(for URL sources it is the docs page title).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import app


DEMO_CHUNKS = [
    app.Chunk(
        "The Adam optimizer maintains first and second moment estimates of the "
        "gradients and uses them to scale each parameter's learning rate.",
        "ml_notes.txt", 1, 0,
    ),
    app.Chunk(
        "Gaussian mixture models represent a distribution as a weighted sum of "
        "Gaussian components and are fitted with expectation maximization.",
        "ml_notes.txt", 2, 0,
    ),
    app.Chunk(
        "PCA (principal component analysis) projects data onto orthogonal "
        "directions that maximize explained variance.",
        "ml_notes.txt", 3, 0,
    ),
    app.Chunk(
        "Support vector machines (SVM) find the maximum-margin separating "
        "hyperplane, with kernels for non-linear boundaries.",
        "ml_notes.txt", 4, 0,
    ),
]

DEMO_CASES = [
    {"question": "How does Adam update learning rates?", "expected_file": "ml_notes.txt", "expected_page": 1},
    {"question": "What is a Gaussian mixture model?", "expected_file": "ml_notes.txt", "expected_page": 2},
    {"question": "How does PCA work?", "expected_file": "ml_notes.txt", "expected_page": 3},
    {"question": "What does SVM do?", "expected_file": "ml_notes.txt", "expected_page": 4},
]


def load_chunks(folder: str) -> list[app.Chunk]:
    chunks: list[app.Chunk] = []
    for path in sorted(Path(folder).rglob("*")):
        if path.suffix.lower() not in (".pdf", ".docx", ".txt"):
            continue
        pages = app.extract_pages(path.name, path.read_bytes())
        chunks.extend(app.chunk_pages(pages, path.name))
    return chunks


def first_relevant_rank(
    hits: list[tuple[app.Chunk, float]],
    expected_file: str,
    expected_page: int | None,
) -> int | None:
    for rank, (chunk, _score) in enumerate(hits, start=1):
        if chunk.filename != expected_file:
            continue
        if expected_page is not None and chunk.page != expected_page:
            continue
        return rank
    return None


def evaluate(chunks: list[app.Chunk], cases: list[dict], k: int) -> int:
    if not chunks:
        print("No chunks to index.")
        return 1
    index = app.BM25Index.build(chunks)
    reciprocal_ranks: list[float] = []
    hits = 0

    print(f"{'hit':<5}{'rank':<6}{'question'}")
    print("-" * 72)
    for case in cases:
        question = case["question"]
        rank = first_relevant_rank(
            index.search(question, top_k=k),
            case["expected_file"],
            case.get("expected_page"),
        )
        hit = rank is not None
        hits += int(hit)
        reciprocal_ranks.append(1.0 / rank if rank else 0.0)
        print(f"{'yes' if hit else 'NO':<5}{str(rank or '-'):<6}{question[:56]}")
        if not hit:
            found = [f"{c.filename} p{c.page}" for c, _ in index.search(question, top_k=k)]
            print(f"      expected {case['expected_file']} "
                  f"p{case.get('expected_page', '*')} · got {found}")

    total = len(cases)
    print("-" * 72)
    print(f"Hit@{k}: {hits / total:.2f}   MRR: {sum(reciprocal_ranks) / total:.2f}   "
          f"chunks: {len(chunks)}   cases: {total}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--docs", help="Folder with PDF/DOCX/TXT files")
    parser.add_argument("--questions", help="JSON file with evaluation cases")
    parser.add_argument("--k", type=int, default=4, help="Top-k to evaluate (default 4)")
    parser.add_argument("--demo", action="store_true", help="Run the built-in demo")
    args = parser.parse_args()

    if args.demo:
        return evaluate(DEMO_CHUNKS, DEMO_CASES, args.k)
    if not args.docs or not args.questions:
        parser.error("provide --docs and --questions, or use --demo")

    chunks = load_chunks(args.docs)
    cases = json.loads(Path(args.questions).read_text())
    return evaluate(chunks, cases, args.k)


if __name__ == "__main__":
    raise SystemExit(main())
