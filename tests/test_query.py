from llm import heuristic_intent, plan_query
from retrieval import BM25Index, Chunk


def test_heuristic_intent():
    assert heuristic_intent("summurize the docs") == "summary"
    assert heuristic_intent("What are the key topics?") == "summary"
    assert heuristic_intent("How many pages are indexed?") == "metadata"
    assert heuristic_intent("How does Adam work?") == "qa"


def test_plan_query_fast_path():
    index = BM25Index.build([Chunk("adam optimizer learning rate", "d.txt", 1, 0)])
    assert plan_query("What is the Adam optimizer?", [], index) is not None
    assert (
        plan_query(
            "What is the Adam optimizer?",
            [{"role": "assistant", "content": "x"}],
            index,
        )
        is None
    )
    plan = plan_query("How many pages are indexed?", [], index)
    assert plan is not None and plan["intent"] == "metadata"


def test_plan_query_defers_on_typo_like_terms():
    index = BM25Index.build([Chunk("adam optimizer learning rate", "d.txt", 1, 0)])
    # Mostly unknown terms -> let the LLM normalize them.
    assert plan_query("What is the quux frobnicator?", [], index) is None
