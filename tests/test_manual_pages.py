"""Pages of a manual, as people add them from a website: found by mistakes on a real one."""

from pathlib import Path

import pytest

import app
import meaning
import outline
import plan
import private_ai
from retrieval import Chunk, best_sentences

TABLE = Path(meaning.__file__).with_name("meaning")
SITE = "https://manual.example/"


def page(name, address, *sections):
    return [Chunk(f"{title} {text}", name, number, 0, url=SITE + address, section=title)
            for number, (title, text) in enumerate(sections, 1)]


EVAL = page(
    "eval() - Manual | Site", "eval",
    ("Never use direct eval()!", "Using it suffers from several problems. It runs the code with the "
     "rights of the caller, so a harmful text can do damage. It is also slow."),
    ("eval() as a string defining a function", "The string requires ( and ) around eval() code."),
    ("eval() returns the value of statements", "eval() returns the last value of eval() code."),
    ("eval() in strict mode is different", "In strict mode eval() has names of its own."),
    ("eval() is an ordinary function", "You can pass eval() to another function."),
    ("eval() with other arguments", "eval() returns anything else unchanged."),
    *[(f"Part {n}", "More about the function and its use in programs.") for n in range(9)],
    ("See also", "Other pages of the manual."))
GUIDE = page(
    "The Guide - Manual | Site", "guide",
    ("Loops and iteration", "Overview: Loops and iteration for while do...while"),
    ("Functions", "Overview: Functions Defining and calling them"),
    ("Promises", "Overview: Promises Using and chaining them"),
    ("See also", "Other pages of the manual."))
OTHER = [chunk for n in range(6) for chunk in page(
    f"Word {n} - Manual | Site", f"word{n}", (f"Word {n}", "What this word means."),
    ("See also", "Other pages of the manual."))]
ALL = EVAL + GUIDE + OTHER


def test_the_reasons_are_sent_not_only_the_title():
    found = [(chunk, 1.0 if chunk is EVAL[0] else 0.5) for chunk in EVAL[:6]]
    sent = best_sentences("Why is eval() dangerous?", found, 400, 0.3, 200)
    assert "rights of the caller" in " ".join(chunk.text for chunk, _score in sent)
    assert not any(chunk.text.startswith(chunk.section) for chunk, _score in sent)


def test_a_question_can_name_a_page():
    def files(question, subjects=()):
        return {chunk.filename for chunk in outline.named(question, list(subjects), ALL)}
    assert files("Which topics does the guide cover?") == {"The Guide - Manual | Site"}
    assert files("Summarize the page about eval()") == {"eval() - Manual | Site"}
    for general in ("What are the key topics?", "Summarize the manual", ""):
        assert len(files(general)) == 8
    policy = [Chunk("Rules", "company-policy.pdf", 1), Chunk("Menu", "lunch.txt", 1)]
    assert outline.named("Summarize the company policy", [], policy) == policy[:1]


def test_sections_of_a_page_without_those_of_every_page():
    [found] = outline.headings(GUIDE, ALL)
    assert found.count == "3 sections"
    assert found.parts[0] == ("Loops and iteration", "for while do...while")


def test_a_manual_is_not_a_list_of_stories():
    assert outline.headlines(EVAL) == []  # five long titles among sixteen


def test_pages_with_the_same_title_stay_apart():
    names = {}
    title = "A page with a rather long title for this site - Learn more about it | Site"
    first, second = (app.source_label(SITE + end, title, names) for end in ("one", "two"))
    assert first != second and len(first) <= 60 and first.startswith("A page with a rather long")
    assert app.source_label(SITE + "one", title, names) == first
    assert app.source_label(SITE + "x/y", "") == "manual.example/x/y"


@pytest.fixture
def table(monkeypatch):
    if not (TABLE / "vectors.npy").is_file():
        pytest.skip("python meaning.py installs the table")
    words = meaning.Table(TABLE)
    monkeypatch.setattr(meaning, "table", lambda: words)
    monkeypatch.setattr(plan, "reader", lambda: None)


def test_the_same_in_nearly_the_same_words_is_said_once(table):
    said = "Using the accessors, which are much faster and safer."
    assert private_ai.without_repeats(f"{said}\n{said.replace('Using', 'Use')}") == said
    different = "- Rent in India is paid monthly.\n- Rent in Nepal is paid monthly."
    assert private_ai.without_repeats(different) == different
    numbers = "- The limit for rent is 60.\n- The limit for rent is 90."
    assert private_ai.without_repeats(numbers) == numbers


def test_a_hindi_answer_from_an_english_page(table):
    question = "garbage collection क्या है?"
    chunk = Chunk("Garbage collection finds and deletes objects that nothing uses.", "g", 1)
    job = private_ai.prepare(question, question, [(chunk, 1.0)], [chunk], detailed=True)
    asked = job["messages"][1]["content"]
    assert "translate what it says" in asked and "Reply in Hindi" in asked and not job["long"]
    answer = "garbage collection वह प्रक्रिया है जिसमें बेकार ऑब्जेक्ट हटाए जाते हैं।"
    assert private_ai.finish(job, answer).startswith(answer)
    question = "iPhone की कीमत क्या है?"
    job = private_ai.prepare(question, question, [(chunk, 1.0)], [chunk])
    assert "could not find" in private_ai.finish(job, "यह जानकारी उपलब्ध नहीं है।")


def explained(chunks, answer, question="Explain garbage collection"):
    job = private_ai.prepare(question, question, [(chunk, 1.0) for chunk in chunks], chunks,
                             detailed=True, form="explain")
    return job, private_ai.finish(job, answer)


def test_long_explanations_say_only_what_the_page_says(table):
    text = ("Garbage collection finds and deletes objects that no other object refers to. It runs "
            "by itself. It is a part of the memory management of the language. An object that is "
            "still in use is never deleted. Large programs can pause for a moment while it runs. "
            "Often it is called GC. You can't start it from your own code, but you can help it by "
            "dropping references to objects that you no longer need in your program. Memory that "
            "was freed is used again for new objects, so the program doesn't grow without end.")
    chunk = Chunk(text, "Garbage collection | Site", 1, 0, url=SITE, section="Garbage collection")
    good = "- An object that is still in use is never deleted."
    made_up = "- Developers choose generational tuning flags for enterprise latency requirements."
    job, answer = explained([chunk], "Garbage collection deletes objects that no other object "
                            f"refers to.\n{good}\n{made_up}")
    assert "five to eight lines" in job["messages"][0]["content"] and job["explained"]
    assert good in answer and "enterprise" not in answer


def test_a_page_with_many_rules_gives_only_those_asked_for(table):
    rules = Chunk("Remote work is allowed up to three days a week with manager approval. "
                  "Passwords must be changed every 90 days. Dress code is business casual.",
                  "policy.txt", 1)
    job, answer = explained(
        [rules], "Remote work is allowed up to three days a week.\n"
        "- Remote work needs the approval of the manager.\n"
        "- Passwords must be changed every 90 days.", "What is the remote work policy?")
    assert job["mixed"] and not job["explained"]
    assert "approval" in answer and "Passwords" not in answer


def test_a_book_is_about_one_subject_on_each_page():
    book = [Chunk(f"Page {n}", "book.pdf", n) for n in range(40)]
    assert private_ai._focused([(book[3], 1.0)], book)
    assert not private_ai._focused([(book[3], 1.0)], book[:10])
    assert not private_ai._focused([], book)


def test_points_are_judged_by_the_line_they_are_from(table):
    rules = Chunk(
        "Annual leave: every permanent employee receives 24 days of paid leave per calendar year.\n"
        "Sick leave: an absence caused by illness needs a certificate from a physician after the "
        "third day.\nFire: when the alarm sounds, leave the building by the stairs.\n"
        "Expenses are submitted within 15 days through the finance portal.\n"
        "The probationary period lasts six months for all new hires.", "policy.txt", 1)
    job = {"question": "Explain the leave rules", "passages": [rules]}
    text = private_ai.only_about(
        "The company policy states that every permanent employee receives 24 days of paid leave "
        "per calendar year.\n\n"
        "- The company policy requires a physician certificate for absences caused by illness "
        "after the third day.\n"
        "- The company policy mandates leaving the building by the stairs when the alarm sounds.\n"
        "- The company policy requires submitting expenses within 15 days through the finance "
        "portal.\n"
        "- The company policy specifies that the probationary period lasts six months for all new "
        "hires.", job)
    assert "24 days" in text and "physician certificate" in text
    assert not any(word in text for word in ("stairs", "expenses", "probationary"))
    expenses = Chunk(
        "Expenses: meals are reimbursed up to 60 USD per day.\nExpenses are submitted within 15 "
        "days through the finance portal.\nDress code is business casual.", "policy.txt", 1)
    text = private_ai.only_about(
        "Meals are reimbursed up to 60 USD per day.\n- Submit them within 15 days through the "
        "finance portal.\n- The dress code is business casual.",
        {"question": "Explain how expenses are handled", "passages": [expenses]})
    assert "portal" in text and "dress" not in text
