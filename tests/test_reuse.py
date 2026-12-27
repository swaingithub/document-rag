"""Saved answers, and what the team used today."""

from types import SimpleNamespace

import pytest

import llm
import privacy
import storage
from helpers import add_file, as_user, labels, press, space, with_token
from privacy import Protection
from test_privacy import QUESTION, ask, last, team, wire  # noqa: F401  (fixtures)


@pytest.fixture
def ready(team, wire):  # noqa: F811
    privacy.save_team_key("Groq", "team key")
    ws, token = team
    return ws, token, wire


def captions(app):
    return " | ".join(c.value for c in app.caption)


# --- the same question again -----------------------------------------------------

def test_same_question_is_answered_without_sending_anything(ready):
    ws, token, wire = ready
    wire.reply = lambda _m: "It is {{PHONE_1}} [people.txt, Page 1]."
    ask(as_user("Ed", ws), QUESTION)
    sent = len(wire.requests)
    app = ask(with_token(ws, token), f"  {QUESTION.upper()} ")  # someone else, another window
    again = last(app, ws)
    assert len(wire.requests) == sent
    assert "98765 43210" in again["content"] and again["sources"] and again["reused"]
    assert "Saved answer from" in captions(app) and "Nothing was sent" in captions(app)
    assert dict(storage.questions_by_person()) == {"ed": 1}  # the guest used none
    assert storage.spent_today()[("", storage.REUSED)] == (1, 0)


def test_a_new_answer_can_be_asked_for(ready):
    ws, _token, wire = ready
    clear = "Which phone number, mail and Aadhaar does the contact list have for Ravi in accounts?"
    app = ask(as_user("Ed", ws), clear)
    assert "Get a new answer" not in labels(app)
    ask(app, clear)  # clear enough to be the same question in the middle of a chat
    assert last(app, ws)["reused"]
    wire.reply = lambda _m: "a better answer"
    sent = len(wire.requests)
    press(app, "Get a new answer")
    assert len(wire.requests) > sent and last(app, ws)["content"] == "a better answer"
    again = last(ask(app, clear), ws)  # the newest one counts
    assert again["reused"] and again["content"] == "a better answer"


def test_short_questions_in_a_chat_are_asked_again(ready):
    ws, _token, wire = ready
    ask(as_user("Ed", ws), "phone number?")
    app = ask(as_user("Ed", ws), QUESTION)
    assert not last(ask(app, "phone number?"), ws).get("reused")


def test_changed_documents_get_a_new_answer(ready):
    ws, _token, wire = ready
    ask(as_user("Ed", ws), QUESTION)
    for change in (lambda: add_file(ws, "more.txt", "Ravi has a new phone since Monday"),
                   lambda: storage.remove_file(ws, "more.txt", "Ed")):
        change()
        sent = len(wire.requests)
        assert not last(ask(as_user("Ed", ws), QUESTION), ws).get("reused")
        assert len(wire.requests) > sent


def test_other_model_or_other_files_get_their_own_answer(ready):
    ws, _token, wire = ready
    add_file(ws, "other.txt", "The phone in accounts is broken")
    ask(as_user("Ed", ws), QUESTION)
    app = as_user("Ed", ws)
    next(s for s in app.selectbox if s.label == "Model").select("openai/gpt-oss-20b").run()
    assert not last(ask(app, QUESTION), ws).get("reused")
    assert not last(ask(as_user("Ed", ws, file_filter=["people.txt"]), QUESTION), ws).get("reused")
    assert last(ask(as_user("Ed", ws), QUESTION), ws)["reused"]


def test_saved_answer_goes_with_its_chat_and_with_time(ready, clock):
    ws, _token, wire = ready
    first = ask(as_user("Ed", ws), QUESTION)
    storage.delete_chat(ws, first.session_state["chat_id"], "Ed")
    with storage._reading() as db:
        assert db.execute("SELECT COUNT(*) FROM answered").fetchone()[0] == 0
    sent = len(wire.requests)
    assert not last(ask(as_user("Ed", ws), QUESTION), ws).get("reused")
    assert len(wire.requests) > sent
    storage.set_timers(ws, None, None, "Ada")
    clock.days = storage.REUSE_DAYS + 1
    assert not last(ask(as_user("Ed", ws), QUESTION), ws).get("reused")


def test_answers_stay_in_their_workspace(ready):
    ws, _token, wire = ready
    ask(as_user("Ed", ws), QUESTION)
    other, _t = space("ed", docs=False)
    add_file(other, "people.txt", "Contact list: Ravi works in accounts, phone 11111 22222")
    sent = len(wire.requests)
    assert not last(ask(as_user("Ed", other), QUESTION), other).get("reused")
    assert len(wire.requests) > sent


def test_follow_ups_errors_and_not_found_are_never_saved(ready):
    ws, _token, wire = ready
    app = ask(as_user("Ed", ws), QUESTION)
    for _ in range(2):  # "his" depends on the chat
        assert not last(ask(app, "and what is his mail?"), ws).get("reused")
    wire.reply = lambda _m: llm.FALLBACK_ANSWER
    for _ in range(2):
        assert not last(ask(as_user("Ed", ws), "Where does Ravi in accounts live now?"), ws).get("reused")

    def broken(_messages):
        raise RuntimeError("down")

    wire.reply = broken
    ask(as_user("Ed", ws), "Which mail does Ravi in accounts use?")
    wire.reply = lambda _m: "fine"
    assert last(ask(as_user("Ed", ws), "Which mail does Ravi in accounts use?"), ws)["content"] == "fine"


def test_secret_workspace_shows_no_saved_ai_answer(ready):
    ws, _token, _wire = ready
    ask(as_user("Ed", ws), QUESTION)
    privacy.save_protection(ws, Protection(True, []), "Ada")
    answer = last(ask(as_user("Ed", ws), QUESTION), ws)
    assert not answer.get("reused") and "AI is off" in answer["content"]


def test_questions_are_not_readable_in_the_database(ready):
    ws, _token, _wire = ready
    ask(as_user("Ed", ws), QUESTION)
    with storage._reading() as db:
        marks = [r["mark"] for r in db.execute("SELECT mark FROM answered")]
    assert len(marks) == 1 and len(marks[0]) == 64 and "ravi" not in marks[0]


# --- today's use -------------------------------------------------------------------

def test_use_is_counted_for_each_model(ready):
    ws, _token, wire = ready
    ask(as_user("Ed", ws), QUESTION)
    requests, tokens = storage.spent_today()[("Groq", "openai/gpt-oss-120b")]
    assert requests == len(wire.requests) and tokens > 50


@pytest.mark.parametrize("part", [
    SimpleNamespace(usage=SimpleNamespace(total_tokens=1234)),
    SimpleNamespace(usage=None, x_groq={"usage": {"total_tokens": 1234}}),
    SimpleNamespace(usage=None, x_groq=SimpleNamespace(usage=SimpleNamespace(total_tokens=1234))),
])
def test_the_providers_own_count_is_used(part):
    assert llm._reported_tokens(part) == 1234


def test_missing_counts_are_estimated():
    assert llm._reported_tokens(SimpleNamespace(usage=None, x_groq=None)) == 0
    assert llm._reported_tokens(SimpleNamespace()) == 0
    assert llm.about_tokens("a" * 400) == 100 < llm.about_tokens("क" * 400)


def test_own_keys_are_not_counted(team, wire):  # noqa: F811
    ws, _token = team
    app = as_user("Ed", ws)
    next(t for t in app.text_input if "API key" in t.label).set_value("my key").run()
    ask(app, QUESTION)
    assert wire.requests and not storage.spent_today()


def test_only_admins_see_todays_use(ready):
    ws, _token, wire = ready
    ask(as_user("Ed", ws), QUESTION)
    ask(as_user("Ed", ws), QUESTION)
    assert "Use today" not in labels(as_user("Ed", ws))
    app = press(as_user("Ada", ws), "Use today")
    assert not app.exception
    text = " ".join([captions(app), *(h.value for h in app.subheader)])
    assert "1 answer came from saved ones" in text and "free plan" in text and "Questions" in text


def test_yesterdays_use_is_gone(ready, clock):
    ws, _token, _wire = ready
    ask(as_user("Ed", ws), QUESTION)
    clock.days = 1
    assert not storage.spent_today() and not storage.questions_by_person()
