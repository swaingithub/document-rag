"""What reaches an AI provider, and what never may."""

import json
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

import llm
import privacy
import sharing
import storage
from helpers import (
    account, add_file, as_user, field, labels, press, space, with_token,
)
from privacy import Mask, Policy, Protection

PERSONAL = {
    "EMAIL": ["ravi.k+1@example.co.in"],
    "UPI": ["ravi@okaxis", "98765.43210@ybl"],
    "PHONE": ["98765 43210", "+91-98765-43210", "09876543210", "+44 20 7946 0958",
              "(212) 555-0142", "९८७६५ ४३२१०", "୯୮୭୬୫୪୩୨୧୦"],
    "AADHAAR": ["2341 2341 2346", "234123412346"],
    "PAN": ["ABCPE1234F"],
    "CARD": ["4111 1111 1111 1111", "5500-0000-0000-0004", "378282246310005"],
}


# --- hiding ------------------------------------------------------------------

@pytest.mark.parametrize("kind, value", [(k, v) for k, vs in PERSONAL.items() for v in vs])
def test_personal_details_are_hidden_and_come_back(kind, value):
    for text in (f"It is {value}.", f"{value}", f"फोन: {value}, ठीक है", f"({value}) and {value}"):
        mask = Mask()
        hidden = mask.hide(text)
        assert value not in hidden and "{{" + kind + "_1}}" in hidden, hidden
        assert "_2" not in hidden and mask.show(hidden) == text


def test_account_numbers_are_known_by_their_label():
    mask = Mask()
    assert mask.hide("A/c No: 123456789012, bank SBI") == "A/c No: {{ACCOUNT_1}}, bank SBI"
    assert "50100 1234 5678" not in mask.hide("Account number 50100 1234 5678")


@pytest.mark.parametrize("text", [
    "Paid on 2026-12-27, Rs 1,25,000.00 for 12 months", "Section 4.2.1, page 118 of 240",
    "ISBN 978-3-16-148410-0", "Order 1234567890", "GPT-4 has 175000000000 parameters",
    "lr = 0.0001, beta = 0.999", "10:30 to 18:00", "Call me @home or @ravi", "ABCDEFGHIJ",
    "2341 2341 2341", "4111 1111 1111 1112", "x@y", "10.0.0.1:8080", "2020-2021 7000-8000",
])
def test_other_numbers_stay(text):
    assert Mask().hide(text) == text


def test_values_keep_their_own_placeholder():
    mask = Mask()
    hidden = mask.hide("a@x.in b@x.in a@x.in")
    assert hidden == "{{EMAIL_1}} {{EMAIL_2}} {{EMAIL_1}}"
    assert mask.hide("ask b@x.in") == "ask {{EMAIL_2}}"
    assert mask.show("**{{EMAIL_2}}** { EMAIL_1 } {{EMAIL_9}}") == "**b@x.in** a@x.in {{EMAIL_9}}"


def test_keys_are_removed_for_good():
    mask = Mask()
    made_up = "sk-" + "a" * 20
    hidden = mask.hide(f"key {made_up} and a@x.in")
    assert made_up not in hidden and made_up not in mask.show(hidden)


# --- everything that leaves the app -------------------------------------------

@pytest.fixture
def wire(monkeypatch):
    """Records each request to a provider; answers with ``reply(messages)``."""
    seen = SimpleNamespace(requests=[], keys=[], addresses=[], reply=lambda _m: "ok")

    def client(*_args, base_url="", api_key="", **_kwargs):
        def create(**request):
            seen.requests.append(request)
            seen.keys.append(api_key)
            seen.addresses.append(str(base_url))
            text = seen.reply(request["messages"])
            if not request.get("stream"):
                message = SimpleNamespace(content=text)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])
            pieces = [text[i:i + 5] for i in range(0, len(text), 5)]
            return iter([SimpleNamespace(choices=[SimpleNamespace(
                delta=SimpleNamespace(content=p), finish_reason=None)]) for p in pieces])
        return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
                               with_options=lambda **_k: client(base_url=base_url, api_key=api_key))

    monkeypatch.setattr(openai, "OpenAI", client)
    seen.text = lambda: json.dumps(seen.requests, ensure_ascii=False, default=str)
    return seen


@pytest.fixture
def team():
    """Private mode as it is from the start: Groq only."""
    privacy.save_policy(Policy())
    account("Ada", "admin")
    account("Ed")
    ws, token = space("ada", docs=False)
    add_file(ws, "people.txt", "Contact list: Ravi works in accounts, phone 98765 43210, "
                               "mail ravi@example.in, Aadhaar 2341 2341 2346")
    storage.accept_invite(storage.create_invite(ws, "editor", "Ada"), "Ed")
    return ws, token


def ask(app, question):
    app.chat_input[0].set_value(question).run()
    assert not app.exception
    return app


def last(app, ws):
    return storage.messages(ws, app.session_state["chat_id"])[-1]


def test_personal_details_never_leave_but_are_in_the_answer(team, wire):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")

    def reply(messages):
        if "query intelligence" in messages[0]["content"]:
            return json.dumps({"standalone_query": "phone of the person with {{EMAIL_1}}",
                               "intent": "qa", "query_variants": ["contact list phone accounts"]})
        return "His number is {{PHONE_1}} [people.txt, Page 1]."

    wire.reply = reply
    app = ask(as_user("Ed", ws), "whose phone is ravi@example.in ?")
    answer = last(app, ws)["content"]
    assert "98765 43210" in answer and "{{" not in answer
    ask(app, "and what about 98765 43210 then, what does this person do?")
    sent = wire.text()
    assert len(wire.requests) >= 3 and "{{PHONE_1}}" in sent and "placeholders such as" in sent
    for detail in ("98765", "43210", "ravi@example", "2341 2341"):
        assert detail not in sent


def test_hiding_can_be_turned_off(team, wire):
    ws, _token = team
    privacy.save_policy(Policy(hide=False))
    privacy.save_team_key("Groq", "team key")
    ask(as_user("Ed", ws), "What is the phone number of Ravi in accounts?")
    assert "98765 43210" in wire.text()


def test_private_mode_goes_only_to_the_approved_provider(team, wire):
    ws, _token = team
    app = as_user("Ed", ws)
    shown = {i.label for i in [*app.selectbox, *app.text_input, *app.checkbox]}
    assert "Provider" not in shown and "Base URL" not in shown
    assert "Embedding model (optional)" not in shown
    field(app.text_input, "Groq API key").set_value("my key").run()
    ask(app, "What is the phone number of Ravi in accounts?")
    assert set(wire.addresses) == {"https://api.groq.com/openai/v1"}
    assert set(wire.keys) == {"my key"}
    assert {r["model"] for r in wire.requests} <= set(privacy.models("Groq"))
    assert any("Groq: not used for training" in c.value for c in app.caption)


def test_rules_changed_while_the_page_was_open(team, wire, monkeypatch):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    app = as_user("Ed", ws)
    real, calls = privacy.load_policy, []

    def changing(accounts):  # the page is drawn with the old rules
        calls.append(1)
        return real(accounts) if len(calls) == 1 else Policy(approved=["OpenAI"])

    monkeypatch.setattr(privacy, "load_policy", changing)
    ask(app, "What is the phone number of Ravi in accounts?")
    assert wire.requests == [] and "Nothing was sent" in last(app, ws)["content"]


def test_the_gate():
    policy, groq = Policy(), llm.PROVIDERS["Groq"]
    privacy.check(policy, "Groq", groq["base_url"], groq["model"])
    for provider, address, model in (
        ("Google Gemini", "", "gemini-3.5-flash-lite"),
        ("Groq", "https://evil.test/v1", groq["model"]),
        ("Groq", groq["base_url"], "groq/compound"), ("Custom", "", ""),
    ):
        with pytest.raises(llm.LLMError, match="Nothing was sent"):
            privacy.check(policy, provider, address, model)
    privacy.check(Policy(private=False), "Custom", "https://x.test", "m")
    assert set(privacy.PROMISES) <= set(llm.PROVIDERS)
    assert not {"Google Gemini", "DeepSeek", "Custom"} & set(privacy.PROMISES)


def test_openrouter_uses_only_hosts_that_keep_nothing():
    body = llm.privacy_extra_body("https://openrouter.ai/api/v1", deny_training=llm.STRICT)
    assert body == {"provider": {"data_collection": "deny", "zdr": True}}
    assert "zdr" not in str(llm.privacy_extra_body("https://openrouter.ai/api/v1"))
    assert llm.privacy_extra_body("https://api.groq.com/openai/v1", deny_training=llm.STRICT) == {}


# --- the team key and its limit ----------------------------------------------

QUESTION = "What is the phone number of Ravi in accounts?"


def test_daily_limit_for_each_person(team, wire, clock):
    ws, token = team
    privacy.save_team_key("Groq", "team key")
    privacy.save_policy(Policy(daily=2))
    app = as_user("Ed", ws)
    assert not [t for t in app.text_input if "API key" in t.label]
    for name in ("Asha", "Bala"):  # the same question again would not count
        ask(app, f"{QUESTION} And of {name}?")
        assert last(app, ws)["content"] == "ok"
    sent = len(wire.requests)
    ask(app, QUESTION)
    assert "used up" in last(app, ws)["content"] and len(wire.requests) == sent
    ask(app, "How many pages are indexed?")  # needs no AI
    assert "people.txt" in last(app, ws)["content"]
    ask(as_user("Ada", ws), QUESTION)  # others have their own
    assert len(wire.requests) > sent

    # New windows don't give guests more.
    for name, expected in (("Dev", "ok"), ("Esha", "ok"), ("Farid", "used up")):
        guest = ask(with_token(ws, token), f"{QUESTION} And of {name}?")
        assert expected in last(guest, ws)["content"]
    clock.days = 1
    assert "ok" == last(ask(as_user("Ed", ws), QUESTION), ws)["content"]


def test_team_key_is_kept_secret(team):
    ws, token = team
    privacy.save_team_key("Groq", "made-up " + "x" * 8 + "1234")
    assert b"made-up" not in b"".join(
        p.read_bytes() for p in Path("rag_stores").glob("docuask.db*"))
    for app in (as_user("Ed", ws), with_token(ws, token), as_user("Ada", ws)):
        seen = str([str(e.proto) for kind in ("text_input", "caption", "markdown", "html", "code")
                    for e in app.get(kind)])
        assert "made-up" not in seen
    admin = as_user("Ada", ws)
    press(admin, "Privacy")
    box = field(admin.text_input, "Team key for Groq")
    assert box.value == "" and box.placeholder == "Saved, ends in 1234"


# --- the admin's window ------------------------------------------------------

def test_privacy_window(team, monkeypatch):
    ws, _token = team
    report = {"ok": False, "message": "no such key", "models": []}
    monkeypatch.setattr(sharing, "check_connection", lambda *_a, **_k: report)
    app = as_user("Ada", ws)
    press(app, "Privacy")
    field(app.text_input, "Team key for Groq").set_value("new key").run()
    field(app.number_input, "Questions a day for each person").set_value(7).run()
    press(app, "Save")
    assert "was not saved: no such key" in app.error[0].value
    assert privacy.team_key("Groq") == "" and privacy.load_policy(True).daily == 50
    report["ok"] = True
    press(app, "Save")
    assert not app.exception and privacy.team_key("Groq") == "new key"
    assert privacy.load_policy(True) == Policy(daily=7)

    press(app, "Privacy")
    field(app.checkbox, "Remove the saved key for Groq").check().run()
    field(app.multiselect, "Approved providers").select("OpenAI").run()
    press(app, "Save")
    assert privacy.team_key("Groq") == ""
    assert field(as_user("Ed", ws).selectbox, "Provider").options == ["Groq", "OpenAI"]

    press(app, "Privacy")
    field(app.toggle, "Private mode").set_value(False).run()
    press(app, "Save")
    assert "Google Gemini" in field(as_user("Ed", ws).selectbox, "Provider").options


def test_only_admins_see_privacy_settings(team):
    ws, token = team
    assert "Privacy" in labels(as_user("Ada", ws))
    for app in (as_user("Ed", ws), with_token(ws, token)):
        assert "Privacy" not in labels(app)


def test_without_accounts(wire):
    """On someone's own computer: a free choice, Groq first, details hidden."""
    ws, token = space(docs=False)
    add_file(ws, "people.txt", "Ravi in accounts has the phone 98765 43210")
    app = with_token(ws, token)
    assert field(app.selectbox, "Provider").value == "Groq"
    field(app.text_input, "API key").set_value("my key").run()
    ask(app, QUESTION)
    assert "98765" not in wire.text() and "{{PHONE_1}}" in wire.text()
    field(app.checkbox, "Hide personal details").uncheck().run()
    ask(app, QUESTION)
    assert "98765 43210" in wire.text()
    field(app.selectbox, "Provider").select("Google Gemini").run()
    assert any("Google trains on what you send" in c.value for c in app.caption)


def test_embeddings_hide_personal_details(monkeypatch):
    ws, token = space(docs=False)
    add_file(ws, "people.txt", "Ravi in accounts has the phone 98765 43210")
    sent = []
    monkeypatch.setattr(llm, "embed_texts",
                        lambda _k, _m, texts, **_kw: sent.extend(texts) or [[1.0]] * len(texts))
    app = with_token(ws, token)
    field(app.text_input, "API key").set_value("my key").run()
    field(app.text_input, "Embedding model (optional)").set_value("m").run()
    press(app, "Build embeddings")
    assert not app.exception and "{{PHONE_1}}" in sent[0]
    assert "98765" not in str(sent)


# --- protection levels --------------------------------------------------------

def protect(ws, secret=False, words=()):
    privacy.save_protection(ws, Protection(secret, list(words)), "Ada")


@pytest.fixture
def no_network(monkeypatch):
    """Any way out to a provider fails the test."""
    calls = []
    for name in ("generate_answer", "rewrite_question", "embed_texts", "check_connection"):
        monkeypatch.setattr(llm, name, lambda *_a, _n=name, **_k: calls.append(_n))
    monkeypatch.setattr(openai, "OpenAI", lambda *_a, **_k: calls.append("client"))
    return calls


@pytest.mark.parametrize("question", [
    QUESTION, "phone?", "Summarize the documents", "How many pages are indexed?",
    "फोन नंबर क्या है?", "and what about his mail address then?",
])
def test_nothing_leaves_a_secret_workspace(team, no_network, question):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    protect(ws, secret=True)
    app = as_user("Ed", ws)
    ask(app, "What does Ravi do in accounts at the company?")
    ask(app, question)
    assert no_network == []
    message = last(app, ws)
    assert not message.get("is_error") and message["sent"] == {"provider": "", "parts": []}
    if question == QUESTION:
        assert "AI is off" in message["content"] and message["sources_expanded"]
        assert "98765 43210" in message["sources"][0][0].text
    assert any("Nothing was sent" in c.value for c in app.caption)
    assert any("AI is off here" in c.value for c in app.caption)
    assert "Provider" not in {s.label for s in app.selectbox}
    assert "Test connection" not in labels(app) and "See what was sent" not in labels(app)


def test_secret_without_accounts(no_network):
    ws, token = space(docs=False)
    add_file(ws, "people.txt", "Ravi in accounts has the phone 98765 43210")
    storage.save_vectors(ws, "m", {i: [1.0] for i, _t in storage.passages_to_embed(ws, "m")})
    protect(ws, secret=True)
    ask(with_token(ws, token), QUESTION)
    assert no_network == []


def test_no_embeddings_from_a_secret_workspace(team, no_network):
    import app as app_module

    ws, _token = team
    protect(ws, secret=True)
    with pytest.raises(llm.LLMError, match="Nothing was sent"):
        app_module.update_embeddings(ws, "key", "https://x.test", "m")
    assert no_network == []


def test_made_secret_while_a_question_is_asked(team, wire, monkeypatch):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    app = as_user("Ed", ws)
    real = storage.add_message

    def add(*args, **kwargs):  # after the page was drawn, before anything is sent
        if args[2]["role"] == "user":
            protect(ws, secret=True)
        return real(*args, **kwargs)

    monkeypatch.setattr(storage, "add_message", add)
    ask(app, QUESTION)
    assert wire.requests == [] and "Nothing was sent" in last(app, ws)["content"]


# --- secret words -------------------------------------------------------------

@pytest.mark.parametrize("word, text", [
    ("Project Falcon", "the PROJECT FALCON plan"), ("Project Falcon", "project-falcon."),
    ("project falcon", "Project\n  Falcon’s"), ("Acme", "(Acme)"), ("R&D-7", "in R&D-7, now"),
    ("C++", "uses C++ here"), ("राजस्थान परियोजना", "राजस्था न परि योजना की लागत"),
    ("ଫାଲକନ", "ଫାଲକନର ମୂଲ୍ୟ"), ("猎鹰计划", "关于猎鹰计划的预算"), ("Проект Сокол", "проект сокол"),
])
def test_secret_words_are_found(word, text):
    mask = Mask([word], personal=False)
    hidden = mask.hide(text)
    assert "{{SECRET_1}}" in hidden and word.casefold() not in hidden.casefold()
    assert word in mask.show(hidden)


def test_secret_words_leave_the_rest_alone():
    assert Mask(["Ram", "Acme"]).hide("Program, Ramp, acmeology") == "Program, Ramp, acmeology"
    mask = Mask(["Falcon", "Project Falcon"])
    assert mask.hide("Project Falcon, Falcon") == "{{SECRET_1}}, {{SECRET_2}}"
    assert Mask(["Acme"]).hide("write to a@acme.com") == "write to {{EMAIL_1}}"
    messages = [{"role": "system", "content": "Use the CONTEXT"}, {"role": "user", "content": "context"}]
    hidden = Mask(["context"]).hide_messages(messages)
    assert hidden[0]["content"].startswith("Use the CONTEXT\n") and hidden[1]["content"] == "{{SECRET_1}}"
    assert messages[0]["content"] == "Use the CONTEXT"


def test_word_list():
    assert privacy.read_words(" Project   Falcon \n\nproject falcon\nx\nAcme") == [
        "Project Falcon", "Acme"]
    with pytest.raises(ValueError, match="at most 200"):
        privacy.read_words("\n".join(f"word {n}" for n in range(201)))


def test_secret_words_never_leave_and_come_back(team, wire):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    protect(ws, words=["Ravi", "people"])
    wire.reply = lambda _m: "{{SECRET_1}} has {{PHONE_1}} [{{SECRET_2}}.txt, Page 1]."
    app = ask(as_user("Ed", ws), "What is the phone number of RAVI in accounts?")
    assert "ravi" not in wire.text().casefold() and "people.txt" not in wire.text()
    answer = last(app, ws)["content"]
    assert "98765 43210" in answer and "Ravi" in answer and "{{" not in answer
    assert any("personal details and secret words are hidden" in c.value for c in app.caption)
    privacy.save_policy(Policy(hide=False))  # the words don't depend on the admin's setting
    wire.requests.clear()
    ask(as_user("Ed", ws), f"{QUESTION} And the mail?")
    assert "ravi" not in wire.text().casefold() and "98765 43210" in wire.text()


# --- see what was sent ---------------------------------------------------------

def test_what_was_sent_is_shown_exactly(team, wire):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")

    def reply(messages):
        if "query intelligence" in messages[0]["content"]:
            return json.dumps({"standalone_query": "phone of Ravi", "intent": "qa",
                               "query_variants": ["contact phone"]})
        return "It is {{PHONE_1}} [people.txt, Page 1]."

    wire.reply = reply
    app = ask(as_user("Ed", ws), "his phone?")
    sent = last(app, ws)["sent"]
    assert sent["provider"] == "Groq"
    assert [p["purpose"] for p in sent["parts"]] == [
        "To understand the question", "To write the answer"]
    assert len(wire.requests) == 2
    for part, request in zip(sent["parts"], wire.requests):
        assert part["model"] == request["model"]
        assert part["instructions"] == request["messages"][0]["content"]
        assert part["text"] == request["messages"][1]["content"]
    press(app, "See what was sent")
    assert not app.exception
    shown = [c.value for c in app.code]
    assert shown == [p["text"] for p in sent["parts"]] and "98765" not in str(shown)


def test_sent_text_goes_with_its_chat(team, wire):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    app = ask(as_user("Ed", ws), QUESTION)
    assert last(app, ws)["sent"]["parts"]
    storage.delete_chat(ws, app.session_state["chat_id"], "Ed")
    assert storage.messages(ws, app.session_state["chat_id"]) == []


# --- the owner's window ---------------------------------------------------------

def test_protection_window(team):
    ws, token = team
    app = as_user("Ada", ws)
    press(app, "Protection")
    field(app.text_area, "Secret words, one per line").set_value("Project Falcon\nAcme").run()
    press(app, "Save")
    assert not app.exception
    assert privacy.load_protection(ws) == Protection(False, ["Project Falcon", "Acme"])
    press(app, "Protection")
    app.radio[-1].set_value(True).run()
    press(app, "Save")
    assert privacy.load_protection(ws) == Protection(True, ["Project Falcon", "Acme"])  # kept
    done = [text for _at, _by, text in storage.events(ws)][:2]
    assert done == ["switched AI off (Secret)", "changed the secret words"]
    press(app, "Protection")
    app.radio[-1].set_value(False).run()
    assert "send passages to an AI provider" in app.warning[0].value

    assert b"Falcon" not in b"".join(p.read_bytes() for p in Path("rag_stores").glob("docuask.db*"))
    for other in (as_user("Ed", ws), with_token(ws, token)):
        assert "Protection" not in labels(other)
        assert "Falcon" not in str([str(e.proto) for kind in ("text_area", "caption", "markdown", "html")
                                    for e in other.get(kind)])


def test_other_workspaces_are_not_affected(team):
    ws, _token = team
    other, _ = space("ada", name="Other")
    protect(ws, secret=True, words=["Acme"])
    assert privacy.load_protection(other) == Protection()


# --- choosing a model -----------------------------------------------------------

def test_groq_models_are_offered_with_their_limits(team, wire):
    ws, _token = team
    privacy.save_team_key("Groq", "team key")
    app = as_user("Ed", ws)
    menu = field(app.selectbox, "Model")
    assert menu.options == [
        "gpt-oss-120b · 200K/day", "gpt-oss-20b · 200K/day", "qwen3.8-27b · 200K/day"]
    assert any("Best answers. Groq's free plan: 200,000 tokens" in c.value for c in app.caption)
    assert menu.value == "openai/gpt-oss-120b" and "100 requests a day" in menu.help
    menu.select("qwen/qwen3.8-27b").run()
    ask(app, QUESTION)
    assert {r["model"] for r in wire.requests} == {"qwen/qwen3.8-27b"}
    assert wire.requests[-1]["reasoning_effort"] == "none"


def test_any_groq_model_can_be_typed_without_private_mode():
    ws, token = space()
    app = with_token(ws, token)
    assert field(app.selectbox, "Model").value == "openai/gpt-oss-120b"
    assert "Model" not in {t.label for t in app.text_input}
    field(app.selectbox, "Provider").select("OpenAI").run()
    assert "Model" in {t.label for t in app.text_input}


@pytest.mark.parametrize("chosen", privacy.models("Groq"))
def test_every_other_model_is_tried_when_one_is_used_up(chosen):
    chain = llm.model_chain("Groq", chosen)
    assert chain[0] == chosen and sorted(chain) == sorted(privacy.models("Groq"))


def test_models_are_described_completely():
    for name, preset in llm.PROVIDERS.items():
        if "about" in preset:
            assert set(preset["about"]) == set(privacy.models(name))
