"""Private AI: the server searches, the visitor's browser writes."""

import base64
import gzip
import hashlib
import io
import re
import zipfile

import pytest
from helpers import ROOT, account, add_file, as_user, chats, space, visit

import app as docuask
import private_ai
import privacy
import storage
from retrieval import Chunk, best_sentences
from text_utils import FALLBACK_ANSWER

LEAVE = "Paid leave: employees get 24 days of paid leave per year."


@pytest.fixture
def browser(monkeypatch):
    """Stands in for the component; ``browser.says`` is what it sends back."""
    class Browser:
        jobs: list = []
        says: dict | None = None

        def __call__(self, key, data, on_answer_change):
            self.jobs.append(data["job"])
            answer = None
            if self.says and data["job"]:
                answer = {"id": data["job"]["id"], **self.says}
            return type("Result", (), {"answer": answer})()

    fake = Browser()
    fake.jobs = []
    monkeypatch.setattr(private_ai, "available", True)
    monkeypatch.setattr(private_ai, "_component", fake)
    return fake


def private(ws, token, **state):
    return visit(workspace_id=ws, workspace_token=token, chat_id="main",
                 who_writes=private_ai.NAME, **state)


def ask(page, question):
    return page.chat_input[0].set_value(question).run()


def test_an_answer_is_written_by_the_browser_and_saved(browser):
    ws, token = space(docs=False)
    add_file(ws, "handbook.txt", LEAVE)
    page = ask(private(ws, token), "How many days of paid leave do employees get?")
    assert not page.exception
    job = [j for j in browser.jobs if j][-1]
    assert "24 days" in job["messages"][1]["content"]
    assert set(job) == {"id", "messages", "long"}  # nothing else goes to the page
    assert chats(ws) == [["How many days of paid leave do employees get?"]]

    browser.says = {"text": "Employees get 24 days. [other.txt, Page 9]", "error": ""}
    page.run()
    question, answer = storage.messages(ws, "main")
    assert answer["content"] == "Employees get 24 days. [handbook.txt, Page 1]"
    assert "the asker's own computer" in answer["note"] and "Not in these" not in answer["note"]
    assert answer["sent"] == {"provider": "", "parts": []}
    assert [c.filename for c, _s in answer["sources"]] == ["handbook.txt"]
    page.run()
    assert len(storage.messages(ws, "main")) == 2 and "_private_job" not in page.session_state


def test_a_word_the_documents_lack_is_pointed_out(browser):
    ws, token = space(docs=False)
    add_file(ws, "handbook.txt", LEAVE)
    browser.says = {"text": "24 days.", "error": ""}
    ask(private(ws, token), "How many days of sick leave do employees get?")
    assert "Not in these passages: sick." in storage.messages(ws, "main")[1]["note"]


def test_a_failed_answer_can_be_tried_again(browser):
    ws, token = space()
    browser.says = {"text": "half", "error": "You stopped this answer."}
    page = ask(private(ws, token), "What does json dumps do with objects?")
    assert storage.messages(ws, "main")[1]["is_error"]
    browser.says = {"text": "It converts them.", "error": ""}
    page.button(key="retry").click().run()
    assert [m["content"] for m in storage.messages(ws, "main")][1].startswith("It converts them.")


def test_answers_of_a_browser_are_never_reused_for_others(browser):
    ws, token = space()
    browser.says = {"text": "Made up.", "error": ""}
    ask(private(ws, token), "What does json dumps do with objects?")
    with storage._reading() as db:
        assert db.execute("SELECT COUNT(*) FROM answered").fetchone()[0] == 0


@pytest.mark.parametrize("says", [{"id": "wrong", "text": "x"}, {"text": 5, "error": None}])
def test_strange_messages_from_the_browser(browser, says):
    ws, token = space()
    browser.says = says
    page = ask(private(ws, token), "What does json dumps do with objects?")
    assert not page.exception
    saved = storage.messages(ws, "main")
    assert len(saved) == (1 if "id" in says else 2)


def test_one_question_at_a_time_and_leaving_the_chat(browser):
    ws, token = space()
    page = ask(private(ws, token), "What does json dumps do with objects?")
    ask(page, "What does it do again with objects?")
    assert len(storage.messages(ws, "main")) == 1
    page.session_state["chat_id"] = "other"
    page.run()
    assert "_private_job" not in page.session_state and browser.jobs[-1] is None


def test_a_question_deleted_meanwhile_gets_no_answer(browser):
    ws, token = space()
    page = ask(private(ws, token), "What does json dumps do with objects?")
    storage.delete_chat(ws, "main", "ann")
    browser.says = {"text": "Too late.", "error": ""}
    page.run()
    assert not page.exception and storage.messages(ws, "main") == []


def test_no_question_goes_to_a_provider(browser, monkeypatch):
    def never(*_a, **_k):
        raise AssertionError("asked a provider")
    for name in ("generate_answer", "rewrite_question", "embed_texts"):
        monkeypatch.setattr("llm." + name, never)
    ws, token = space()
    browser.says = {"text": "Yes.", "error": ""}
    page = ask(private(ws, token, **{"api_key_Groq": "x"}), "json?")
    ask(page, "and what about it?")
    assert not page.exception and len(storage.messages(ws, "main")) == 4


def test_private_mode_offers_it_but_ai_off_does_not(browser):
    account("ann")
    privacy.save_policy(privacy.Policy(private=True))
    ws, _ = space("ann")
    assert "who_writes" in [r.key for r in as_user("ann", ws).radio]
    privacy.save_protection(ws, privacy.Protection(secret=True), "ann")
    assert "who_writes" not in [r.key for r in as_user("ann", ws).radio]


def test_the_choice_survives_leaving_the_workspace(browser):
    ws, token = space()
    page = visit(workspace_id=ws, workspace_token=token)
    assert page.radio(key="who_writes").value != private_ai.NAME
    page.radio(key="who_writes").set_value(private_ai.NAME).run()
    del page.session_state["workspace_id"]
    page.run()
    page.session_state["workspace_id"] = ws
    page.run()
    assert not page.exception and page.radio(key="who_writes").value == private_ai.NAME


def test_without_the_server_part_it_is_not_offered():
    ws, token = space()
    assert "who_writes" not in [r.key for r in visit(workspace_id=ws, workspace_token=token).radio]


def test_the_real_component_can_be_drawn(monkeypatch):
    monkeypatch.setattr(private_ai, "available", True)
    ws, token = space()
    page = ask(private(ws, token), "What does json dumps do with objects?")
    assert not page.exception and "_private_job" in page.session_state


# ---- What is sent, and what is made of the answer ----

def job(question, *texts, summary=False):
    found = [(Chunk(text, f"{n}.txt", n + 1, 0), 1.0) for n, text in enumerate(texts)]
    return private_ai.prepare(question, question, found, [], summary=summary)


def test_only_the_best_sentences_are_sent():
    filler = " ".join(f"Rule {n} says something about chairs and tables." for n in range(80))
    found = [(Chunk(f"{filler} The notice period is 60 days. {filler}", "a.txt", 3, 1), 2.0),
             (Chunk("Lunch is at noon.", "b.txt", 1), 1.0)]
    best = best_sentences("How long is the notice period?", found)
    assert "notice period is 60 days" in best[0][0].text
    assert sum(len(c.text) for c, _s in best) <= 710
    assert (best[0][0].filename, best[0][0].page) == ("a.txt", 3)
    assert best_sentences("anything", found[1:]) == found[1:]  # short enough already


def test_text_without_sentences_is_cut():
    row = "red 12 blue 14 green 15 " * 200
    best = best_sentences("notice", [(Chunk(row + "notice 60 " + row, "t.csv", 1), 1.0)])
    assert "notice 60" in best[0][0].text and len(best[0][0].text) <= 710
    letters = [(Chunk("क" * 5000, "h.txt", 1), 1.0)]
    assert best_sentences("क", letters)


def test_the_model_never_gets_more_than_it_can_read():
    long = ["ଓଡ଼ିଆ ଭାଷା " * 400] * 12
    made = job("ସାରାଂଶ " * 2000, *long, summary=True)
    # Measured: at most one token for each 2 bytes, in any of these languages.
    assert sum(len(m["content"].encode()) for m in made["messages"]) < 3 * 4096


def test_it_is_told_the_language():
    assert job("वेतन कब मिलता है?", "वेतन 5 तारीख को।")["messages"][1]["content"].endswith(
        "Reply in Hindi (हिन्दी).")
    assert job("पगार कधी मिळतो आणि कसे?", "पगार 5 तारखेला.")["messages"][1]["content"].endswith(
        "Reply in Marathi (मराठी).")
    assert "Reply in" not in job("When?", "Now.")["messages"][1]["content"]


@pytest.mark.parametrize("text, answer", [
    ("<think>\n\n</think>\n\nIt is 60 days.", "It is 60 days. [1.txt, Page 2]"),
    ("It is 60 days. [0.txt, Page 1]", "It is 60 days. [1.txt, Page 2]"),
    (f"The documents say nothing about it.\n\n{FALLBACK_ANSWER}", FALLBACK_ANSWER),
    ("", FALLBACK_ANSWER),
    ("The context states that it is 60 days.", "It is 60 days. [1.txt, Page 2]"),
    ("According to the provided documents, it is 60 days.", "It is 60 days. [1.txt, Page 2]"),
    ("<think> never ends", FALLBACK_ANSWER),
    ("It is" + " क्लिंट्स" * 9, FALLBACK_ANSWER),
])
def test_the_app_finds_the_source_itself(text, answer):
    assert private_ai.finish(job("How long?", "Lunch is at noon.", "Notice: 60 days."),
                             text) == answer


def test_repeats_and_filler_are_removed():
    question = "Explain the rules for meals."
    text = ("- Meals are paid up to 60 USD per day.\n- Meals are paid up to 60 USD.\n-\n"
            "- Explain the rules for meals.\n- The document does not specify more.\n"
            "- Flights must be in economy class.")
    assert private_ai.without_repeats(text, question) == (
        "- Meals are paid up to 60 USD per day.\n- Flights must be in economy class.")
    rules = "Meals: 60 USD a day. Flights: economy class."
    long = private_ai.prepare(question, question, [(Chunk(rules, "a.txt", 1), 1.0)],
                              [], detailed=True)
    assert private_ai.finish(long, text) == (
        "Meals are paid up to 60 USD per day.\n\n- Flights must be in economy class. "
        "[a.txt, Page 1]")


def test_numbers_that_are_not_in_the_documents():
    text = [(Chunk("Up to 1,500 USD. Links work for 7 days. ଦିନ ୧୪", "a.txt", 1), 1.0)]
    made = private_ai.prepare("Explain for 3 people", "x", text, [], detailed=True)
    good = "It is 1500 USD, for seven days, 14 days or 3 people. No one else."
    assert private_ai.made_up_numbers(good, made) == []
    assert private_ai.made_up_numbers("1. Open it.\n2. Save it.", made) == []
    assert private_ai.made_up_numbers("Invite up to six people for ८ days", made) == ["6", "8"]
    assert "six" not in private_ai.finish(made, "Links work for 7 days.\n- Invite six people.")


def test_the_section_names_what_was_asked(browser):
    from test_outline import BOOK
    ws, token = space(docs=False)
    storage.add_files(ws, [("book.pdf", BOOK)], "")
    browser.says = {"text": "A matrix has 3 rows and 4 columns.", "error": ""}
    ask(private(ws, token), "How many rows and columns does a matrix have?")
    job = [j for j in browser.jobs if j][-1]
    section = "2.1 Systems of Equations (chapter Linear Algebra)"
    assert f"Section: {section}" in job["messages"][1]["content"]
    assert f"From the section: {section}" in storage.messages(ws, "main")[1]["note"]


def test_a_question_in_another_language_misses_no_words():
    text = [Chunk("Salary comes on the first.", "a.txt", 1)]
    assert private_ai.unmentioned("वेतन कब आता है?", text) == []
    assert private_ai.unmentioned("When is the picnic?", text) == ["picnic"]


def test_a_made_up_number_is_pointed_out(browser):
    ws, token = space(docs=False)
    add_file(ws, "handbook.txt", LEAVE)
    browser.says = {"text": "Employees get 30 days.", "error": ""}
    ask(private(ws, token), "How many days of paid leave do employees get?")
    assert "Careful: 30 is not in these passages." in storage.messages(ws, "main")[1]["note"]


def test_a_fact_gets_a_short_answer_and_a_topic_a_long_one():
    text = [(Chunk("Travel costs: hand in the bill within 15 days. Hotels: up to 3500. "
                   "Pay day: the 5th of the month.", "a.txt", 1), 1.0)]
    def made(question, **options):
        return private_ai.prepare(question, question, text, [], **options)
    assert not made("How much is paid for hotels?", detailed=True)["long"]
    assert not made("Explain the travel costs")["long"]
    long = made("Explain the travel costs", detailed=True)
    assert long["long"] and [c.text for c in long["passages"]] == [
        "Travel costs: hand in the bill within 15 days."]


def test_a_wrong_not_found_shows_what_comes_closest():
    text = [(Chunk("Travel: bills within 15 days. Hotels cost up to 3500.", "a.txt", 1), 1.0),
            (Chunk("Lunch is at noon.", "a.txt", 2), 1.0)]
    made = private_ai.prepare("What do hotels cost?", "What do hotels cost?", text, [])
    for refusal in ("The provided context does not mention hotels.", FALLBACK_ANSWER,
                    "The provided documents contain no prices of hotels. None were uploaded."):
        answer = private_ai.finish(made, refusal)
        assert answer.startswith(private_ai.NEAREST) and "up to 3500" in answer
    assert private_ai.finish(made, "They cost up to 3500.").startswith("They cost up to 3500.")
    assert private_ai.finish(made, "Yes.").startswith("Yes.")
    made = private_ai.prepare("What do boats cost?", "What do boats cost?", text, [])
    assert private_ai.finish(made, FALLBACK_ANSWER) == FALLBACK_ANSWER


def test_a_long_answer_is_cut_and_a_summary_has_no_single_source():
    assert len(private_ai.finish(job("q", "text"), "a" * 99_999)) < private_ai.LONGEST_ANSWER + 50
    assert private_ai.finish(job("q", "text", summary=True), "- Red\n- Blue") == "- Red\n- Blue"


# ---- The files for the browser ----

def test_the_server_hands_out_only_these_files():
    from starlette.testclient import TestClient
    from starlette.applications import Starlette
    from starlette.routing import Route

    import server
    client = TestClient(Starlette(routes=[Route("/private-ai/{name}", server.web_file)]))
    library = client.get("/private-ai/web-llm.js")
    assert library.headers["content-type"].startswith("text/javascript")
    assert "WebWorkerMLCEngineHandler" in library.text
    assert "web-llm.js" in client.get("/private-ai/worker.js").text
    assert set(client.get("/private-ai/model-files.json").json()) == {"light", "standard", "strong"}
    for other in ("private_ai.js", "..%2Fapp.py", "web-llm.LICENSE.txt"):
        assert client.get(f"/private-ai/{other}").status_code == 404


def test_the_library_is_the_published_one():
    code = gzip.decompress((ROOT / "web" / "web-llm.js.gz").read_bytes())
    assert hashlib.sha256(code).hexdigest() == LIBRARY_SHA256
    for model in private_ai.MODELS:
        assert model["id"].encode() in code
    assert "COPY web ./web" in (ROOT / "Dockerfile").read_text()


def test_every_model_is_complete_and_can_be_told_apart():
    sizes = set()
    for model in private_ai.MODELS:
        files = {name: sha256 for name, _size, sha256 in private_ai.FILES[model["key"]]}
        assert {"mlc-chat-config.json", "tokenizer.json", "tensor-cache.json",
                "model.wasm"} < set(files)
        assert all(len(sha256) == 64 for sha256 in files.values())
        checks = model["integrity"]
        for name, value in {"mlc-chat-config.json": checks["config"],
                            "model.wasm": checks["model_lib"], **checks["tokenizer"]}.items():
            assert base64.b64decode(value.removeprefix("sha256-")).hex() == files[name]
        # Fixed versions, not "main", which someone could change.
        assert re.search(r"/resolve/[0-9a-f]{40}/$", model["files"])
        assert re.search(r"/[0-9a-f]{40}/web-llm-models/", model["program"])
        sizes.add(sum(size for _name, size, _sha256 in private_ai.FILES[model["key"]]))
    assert len(sizes) == len(private_ai.MODELS) == 3  # a saved file is recognised by its size
    assert private_ai.MODELS[1]["file"] == "DocuAsk private AI.model"  # people have this one


LIBRARY_SHA256 = "2655840c7eb90cd8b310a3e3394a91fae30d20012fd8274e9291d688e88325b5"


# ---- Taking the documents along ----

def test_download_gives_back_every_word_once():
    words = [f"word{n}" for n in range(1000)]
    chunks = docuask.chunk_pages([(1, " ".join(words)), (2, "The end.")], "a/b:c.pdf")
    assert len(chunks) > 3
    with zipfile.ZipFile(io.BytesIO(docuask.documents_zip(chunks[::-1]))) as archive:
        assert archive.namelist() == ["a_b_c.pdf.txt"]
        text = archive.read("a_b_c.pdf.txt").decode()
    assert text == f"--- Page 1 ---\n{' '.join(words)}\n\n--- Page 2 ---\nThe end."


def test_download_names_are_safe_and_different():
    chunks = [Chunk("x", name, 1) for name in ("a?", "a*", "../../etc", "", "ନିୟମ.pdf")]
    with zipfile.ZipFile(io.BytesIO(docuask.documents_zip(chunks))) as archive:
        names = archive.namelist()
    assert len(set(names)) == 5 and not any("/" in name or "\\" in name for name in names)
    assert "ନିୟମ.pdf.txt" in names


def test_only_editors_can_download():
    account("ann")
    ws, _ = space("ann")

    def labels(page):
        return [button.label for button in page.get("download_button")]

    assert "Download as text" in labels(as_user("ann", ws))
    account("bob")
    storage.accept_invite(storage.create_invite(ws, "viewer", "ann"), "bob")
    assert "Download as text" not in labels(as_user("bob", ws))


RULES = [
    "Annual leave: every employee receives 24 days of paid leave per year.",
    "Notice period: either party may terminate the contract with 60 days of written notice.",
    "Salary is transferred to the bank account on the last working day of each month.",
    "Travel: journeys by train are booked in second class; flights in economy.",
    "Remote work: employees may work outside the office up to three days a week.",
    "Passwords must be changed every 90 days and may not be reused.",
    "Laptops: the company provides a notebook computer and replaces it every three years.",
    "Visitors must register at the reception and wear a badge at all times.",
    "Parking spaces are assigned by the facility team; bicycles go in the basement.",
    "Overtime is compensated with time off within the following three months.",
    "The canteen serves lunch from 12:00 to 14:00; vegetarian dishes are available daily.",
    "Expenses are submitted within 15 days through the finance portal.",
]


def test_a_short_answer_gets_few_rules_each_on_its_own_line():
    chunk = Chunk(" ".join(RULES), "policy.txt", 1)
    question = "How long is the notice period?"
    job = private_ai.prepare(question, question, [(chunk, 1.0)], [chunk], form="fact")
    sent = job["passages"][0].text
    assert RULES[1] in sent.split("\n")
    assert len(sent) < len(chunk.text) / 2 and "14:00" not in sent
    # A very short text is sent in full, but its rules are apart too.
    chunk = Chunk(" ".join(RULES[:3]), "policy.txt", 1)
    job = private_ai.prepare(question, question, [(chunk, 1.0)], [chunk], form="fact")
    assert job["passages"][0].text.split("\n") == RULES[:3]


def test_a_text_in_another_script_is_not_cut_short():
    text = " ".join(f"नियम {n}: कर्मचारी को यह फ़ॉर्म कार्यालय में जमा करना होता है।" for n in range(1, 13))
    chunk = Chunk(text, "niyam.txt", 1)
    question = "How many days of notice?"
    job = private_ai.prepare(question, question, [(chunk, 1.0)], [chunk], form="fact")
    assert "नियम 12" in job["passages"][0].text


RENTAL = (
    "Rental agreement for flat 4B, Rose Garden Road 12. 1. Start and length The rental starts on "
    "1 March and runs for 11 months. After that it continues from month to month, unless one side "
    "ends it with a letter. 2. Rent and other costs The rent is 18,500 rupees per month and is "
    "paid before the 5th. Water is included. Electricity is billed by the meter, and the tenant "
    "pays the provider directly. If the rent arrives late, 200 rupees are added for each day. "
    "3. Deposit Before moving in, the tenant pays a deposit of 55,500 rupees. The owner returns "
    "it within 45 days after the keys are handed back. Small nail holes count as normal wear. "
    "4. Living in the flat At most four people may live in the flat. Visitors can stay up to 14 "
    "nights in a row. Handing the flat to someone else for money, also through holiday websites, "
    "is forbidden. Rubbish is collected on Mondays and Thursdays. Walls may be painted in light "
    "colours, but have to be white again at the end. 5. Ending the agreement The tenant can end "
    "the agreement with one month of written notice. The owner needs to give three months. All "
    "four keys must be returned; a missing key costs 350 rupees.")


def rental(question, form):
    chunk = Chunk(RENTAL, "rental.pdf", 1)
    return private_ai.prepare(question, question, [(chunk, 1.0)], [chunk], detailed=True, form=form)


def test_an_explanation_gets_the_whole_section():
    for question, first, inside in (
        ("Explain the deposit rules", "3. Deposit", "within 45 days"),  # it says "it" there
        ("Explain the rent", "2. Rent", "Water is included"),  # not "1. ... The rental starts"
        ("What are the rules for living in the flat?", "4. Living", "Mondays"),
    ):
        job = rental(question, "list" if question.startswith("What") else "explain")
        assert len(job["passages"]) == 1
        sent = job["passages"][0].text
        assert sent.startswith(first) and inside in sent and sent.count("\n") >= 2
    assert not rental("Explain the garden", "explain")["passages"][0].text.startswith("4.")


def test_nothing_found_means_a_second_look_at_more_text():
    job = rental("When is the trash picked up?", "fact")
    job["passages"] = [Chunk("Water is included.", "rental.pdf", 1)]
    assert private_ai.second_look(job, "On Mondays the water is included.") is None
    for text in (FALLBACK_ANSWER, "The document does not mention trash."):
        wider = private_ai.second_look(job, text)
        assert "Mondays" in wider["messages"][1]["content"] and wider["id"] != job["id"]
        assert private_ai.second_look(wider, text) is None  # only once
    # It has seen everything already.
    assert private_ai.second_look({**job, "passages": wider["passages"]}, FALLBACK_ANSWER) is None


def test_a_second_look_needs_something_from_the_text():
    job = {**rental("Is the internet included?", "fact")}
    job["passages"] = [Chunk("Water is included.", "rental.pdf", 1)]
    wider = private_ai.second_look(job, FALLBACK_ANSWER)
    assert wider["missing"] == ["internet"]
    assert "not included" not in private_ai.finish(wider, "The internet is not included in the rental.")


def test_after_a_second_look_the_nearest_sentences_are_still_shown():
    job = rental("What does a missing key cost?", "fact")
    job["passages"] = [Chunk("All four keys must be returned; a missing key costs 350 rupees.",
                             "rental.pdf", 1)]
    wider = private_ai.second_look(job, FALLBACK_ANSWER)
    answer = private_ai.finish(wider, FALLBACK_ANSWER)
    assert answer.startswith(private_ai.NEAREST) and "350 rupees" in answer
    silent = private_ai.finish(wider, "The document does not specify what a key costs.")
    assert silent == answer
    said = 'The line that decides it is: "A missing key costs 350 rupees."'
    assert private_ai.finish(wider, said) == "A missing key costs 350 rupees. [rental.pdf, Page 1]"


def test_a_second_look_must_answer_from_a_line_about_it():
    job = rental("What does a lost key cost?", "fact")
    job["passages"] = [Chunk("Water is included.", "rental.pdf", 1)]
    wider = private_ai.second_look(job, FALLBACK_ANSWER)
    assert "4 people" not in private_ai.finish(wider, "At most 4 people may live there.")
    assert "350" in private_ai.finish(wider, "A missing key costs 350 rupees.")


def test_the_browser_gets_the_second_look(browser):
    ws, token = space(docs=False)
    add_file(ws, "rental.txt", RENTAL)
    page = ask(private(ws, token), "Which day is garbage day?")
    first = [j for j in browser.jobs if j][-1]
    browser.says = {"text": FALLBACK_ANSWER, "error": ""}
    page.run()
    jobs = {j["id"]: j for j in browser.jobs if j}
    assert first["id"] in jobs and len(jobs) == 2  # asked twice, not more
    second = [j for j in jobs.values() if j["id"] != first["id"]][0]
    assert "Mondays" in second["messages"][1]["content"] and set(second) == {"id", "messages", "long"}
    assert len(storage.messages(ws, "main")) == 2 and "_private_job" not in page.session_state
