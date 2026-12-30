"""Questions about a document as a whole are answered with its chapters."""

import pytest
from helpers import chats, space, use_local_model, visit, with_token

import outline
import plan
import storage
from retrieval import Chunk

BOOK = [
    Chunk("Mathematics for Everyone. A book about topics in mathematics.", "book.pdf", 1),
    Chunk("Contents Foreword 1 Part I Foundations 9 1 Introduction and Motivation 11 "
          "1.1 Finding Words 12 1.2 Two Ways to Read 13 2 Linear Algebra 17 2.1 Systems of "
          "Equations 19 2.2 Matrices 22 2.3 Vector Spaces 35 Exercises 64 3 Vector-Valued "
          "Functions 70", "book.pdf", 3),
    Chunk("ii Contents 3.1 Norms 71 3.2 Inner Products 72 3.10 Further Reading 94 "
          "Part II Problems 98 4 When Models Meet Data 99 4.1 Data, Models, and Learning 101 "
          "References 120 Index 130", "book.pdf", 4),
    *[Chunk(f"2.1 Systems of Equations {page} A matrix has 3 rows and 4 columns.", "book.pdf",
            page) for page in range(5, 40)],
]
LEAFLET = [Chunk("Opening hours: 9 to 5. Section 2.1 Parking 30 cars.", "leaflet.txt", 1)]


def test_chapters_and_sections_are_read_from_the_contents():
    found = outline.find(BOOK + LEAFLET)
    assert [contents.filename for contents in found] == ["book.pdf"]
    chapters = found[0].chapters
    assert [(c.number, c.title, c.page) for c in chapters] == [
        (1, "Introduction and Motivation", 11), (2, "Linear Algebra", 17),
        (3, "Vector-Valued Functions", 70), (4, "When Models Meet Data", 99)]
    assert chapters[2].sections == [
        ("3.1", "Norms", 71), ("3.2", "Inner Products", 72), ("3.10", "Further Reading", 94)]
    assert [chunk.page for chunk in found[0].chunks] == [3, 4]


def test_contents_with_dots_and_without_sections():
    text = ("Table of Contents Chapter 1: Getting Started ........ 3 Chapter 2: Cooking Rice "
            "........ 9 Chapter 3: Soups and Stews ........ 21")
    chapters = outline.find([Chunk(text, "cook.pdf", 2)])[0].chapters
    assert [(c.title, c.page) for c in chapters] == [
        ("Getting Started", 3), ("Cooking Rice", 9), ("Soups and Stews", 21)]


def test_the_structure_for_an_ai_and_for_reading():
    found = outline.structures(BOOK + LEAFLET, {})
    assert [(source.filename, source.count) for source in found] == [
        ("book.pdf", "4 chapters with 9 sections")]
    text = outline.as_passages(found)[0].text
    assert text.startswith("Parts: 4 chapters with 9 sections\n- 1. Introduction and Motivation")
    assert "3. Vector-Valued Functions (page 70): Norms; Inner Products" in text
    short = outline.as_passages(found, room=120)[0].text  # titles first, then fewer of them
    assert "Norms" not in short and "(and 1 more)" in short
    assert "**4 chapters with 9 sections**" in outline.as_answer(found)
    assert "- **2. Linear Algebra (page 17)**: Systems of Equations; Matrices" in (
        outline.as_answer(found))


def test_the_start_of_each_section_is_known():
    found = outline.sections(BOOK + LEAFLET)
    assert found.starts[3] == ({"system", "equation"}, "book.pdf")  # page 5
    assert found.titles[10] == "2.1 Systems of Equations (chapter Linear Algebra)"
    assert found.titles[1] == found.titles[-1] == ""  # the contents, and another file


@pytest.fixture
def overview(monkeypatch):
    monkeypatch.setattr(plan, "form_of", lambda _question, _index=None: "overview")


def test_the_ai_answers_with_the_structure(overview, answers):
    ws, token = space(docs=False)
    storage.add_files(ws, [("book.pdf", BOOK), ("leaflet.txt", LEAFLET)], "")
    page = use_local_model(with_token(ws, token))
    page.chat_input[0].set_value("How many topics are thre ?").run()
    assert not page.exception
    assert "Parts: 4 chapters with 9 sections" in answers[0] and "Opening hours" in answers[0]


def test_it_also_works_after_other_questions(overview, answers):
    ws, token = space(docs=False, messages=[
        {"role": "user", "content": "What is a matrix?"}, {"role": "assistant", "content": "It is"}])
    storage.add_files(ws, [("book.pdf", BOOK)], "")
    page = use_local_model(with_token(ws, token, chat_id="main"))
    page.chat_input[0].set_value("key topics").run()
    assert not page.exception and "Parts: 4 chapters" in answers[0]


def test_without_an_ai_the_structure_is_shown(overview, answers):
    ws, token = space(docs=False)
    storage.add_files(ws, [("book.pdf", BOOK)], "")
    page = visit(workspace_id=ws, workspace_token=token, chat_id="main")  # no key at all
    page.chat_input[0].set_value("How many topics are thre ?").run()
    assert not page.exception and not answers
    assert "**4 chapters" in chats(ws)[0][1] and "When Models Meet Data" in chats(ws)[0][1]


def test_sections_are_found_by_their_numbers_and_marks():
    body = "The words of this part go on for a while, so that it is a section and no list. " * 3
    text = " ".join(f"{n}. Title {n} {body}" for n in range(1, 5))
    assert [text[at:at + 8] for at in outline._breaks(text)] == [f"{n}. Title" for n in range(1, 5)]
    assert len(outline._breaks(f"## One {body} ## Two {body} ## Three {body}")) == 3
    assert outline._breaks("1. Open it. 2. Close it. 3. Go home.") == []  # steps
    assert outline._breaks(body) == [] and outline._breaks("") == []


def test_overlapping_passages_are_joined_once():
    words = [f"word{n}" for n in range(60)]
    first, second = " ".join(words[:40]), " ".join(words[30:])
    text, starts = outline._joined([Chunk(first, "a", 1, 0), Chunk(second, "a", 1, 1)])
    assert text == " ".join(words) and [at for at, _c in starts] == [0, text.index("word30")]
