"""Press every button in the app and check that it does its job (no accounts)."""

import html
import re

import pytest

import llm
import storage
from helpers import (
    add_file, button, chats, field, files, labels, press, space, upload, use_local_model,
    visit, with_token,
)
from language import words

SUMMARY, TOPICS, PAGES = (
    "Summarize the documents", "What are the key topics?", "How many pages are indexed?")


@pytest.fixture
def team():
    ws, token = space()
    return ws, use_local_model(with_token(ws, token))


def test_open_and_create_workspace():
    app = visit()
    app.text_input[0].set_value("wrong")
    press(app, "Open workspace")
    assert "Invalid workspace token" in app.error[0].value
    app.text_input[0].set_value("1" * 20)
    press(app, "Open workspace")
    assert "No workspace has this token" in app.error[0].value

    press(app, "Create a new workspace")
    field(app.text_input, "Name").set_value("Sales team")
    press(app, "Create workspace")
    assert not app.exception
    token = app.code[0].value
    assert re.fullmatch(r"([0-9a-f]{5}-){3}[0-9a-f]{5}", token)
    press(app, "I've saved it")
    assert not app.warning
    assert storage.find_by_token(token).name == "Sales team"

    other = visit()
    other.text_input[0].set_value(token)
    press(other, "Open workspace")
    assert "Add documents" in labels(other)


@pytest.mark.parametrize("label", [SUMMARY, TOPICS, PAGES])
def test_suggested_questions(team, answers, label):
    ws, app = team
    press(app, label)
    assert not app.exception
    [(question, answer)] = chats(ws)
    assert question == label and "guide.txt" in answer


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": SUMMARY},
     {"role": "assistant", "content": "Failed", "is_error": True}],
    [{"role": "user", "content": SUMMARY}],  # stopped half-way
])
def test_try_again(answers, clock, messages):
    ws, token = space(messages=messages)
    clock.days = 0.01
    app = use_local_model(with_token(ws, token, chat_id="main"))
    press(app, "Try again")
    assert not app.exception
    [(question, answer)] = chats(ws)
    assert question == SUMMARY and "It converts" in answer


def test_someone_elses_open_question_is_left_alone(answers):
    ws, token = space(messages=[{"role": "user", "content": SUMMARY}])
    app = with_token(ws, token, chat_id="main")
    assert "Try again" not in labels(app)
    assert any("being written" in c.value for c in app.main.caption)


def test_missing_key_is_explained(team):
    ws, app = team
    field(app.selectbox, "Provider").select("OpenRouter").run()
    press(app, SUMMARY)
    assert not app.warning  # nobody did anything wrong
    assert any("API key" in one.value for one in app.main.caption)
    assert "Try again" in labels(app) and button(app, "Test connection").disabled


def test_test_connection(team, monkeypatch):
    report = {"ok": True, "message": "ready", "models": []}
    monkeypatch.setattr(llm, "check_connection", lambda *_a, **_k: report)
    ws, app = team
    press(app, "Test connection")
    assert app.success[0].value == "ready"
    report.update(ok=False, message="no such model", models=["model-a"])
    press(app, "Test connection")
    assert app.error[0].value == "no such model"
    assert any(c.value == "model-a" for c in app.code)


def test_build_embeddings_and_rebuild_for_another_model(team, monkeypatch):
    sizes = {"small": 2, "large": 3}
    monkeypatch.setattr(
        llm, "embed_texts", lambda _k, model, texts, **_kw: [[1.0] * sizes[model] for _ in texts])
    ws, app = team
    for model in sizes:
        field(app.text_input, "Embedding model (optional)").set_value(model).run()
        press(app, "Build embeddings")
        assert not app.exception and app.success[0].value == "Embedded 1 passages."
        found = storage.library(storage.workspace(ws))
        assert found.embeddings.shape == (1, sizes[model])


def test_upload_replace_and_keep_both(team):
    ws, app = team
    upload(app, "notes.txt", b"Leave is 20 days")
    assert not app.exception and files(ws) == ["guide.txt", "notes.txt"]
    upload(app, "notes.txt", b"Leave is 25 days")
    texts = [c.text for c in storage.library(storage.workspace(ws)).chunks]
    assert "Leave is 25 days" in texts and "Leave is 20 days" not in texts
    app.sidebar.file_uploader[0].upload("notes.txt", b"Another office", "text/plain").run()
    field(app.checkbox, "Replace the old version").uncheck().run()
    press(app, "Add documents")
    assert len(storage.library(storage.workspace(ws)).chunks) == 3


def test_first_upload_is_on_the_main_page():
    ws, token = space(docs=False)
    app = with_token(ws, token)
    app.main.file_uploader[0].upload("empty.txt", b"  ", "text/plain").run()
    press(app, "Add documents")
    assert "no readable text" in app.error[0].value and files(ws) == []


def test_add_web_pages_reports_problems(team):
    ws, app = team
    assert button(app, "Add web pages").disabled
    app.text_area[0].set_value("ftp://example.com/x").run()
    press(app, "Add web pages")
    assert "only http/https" in app.error[0].value
    assert button(app, "Add from Drive").disabled
    assert button(app, "Sync SharePoint folder").disabled


def test_theme(team):
    ws, app = team
    assert storage.workspace(ws).theme == "Light"  # new workspaces
    press(app, "Dark mode")
    assert storage.workspace(ws).theme == "Dark"
    press(app, "Light mode")
    assert storage.workspace(ws).theme == "Light"


def test_delete_one_file(team):
    ws, app = team
    add_file(ws, "my_notes*.txt", "text")
    app.run().button(key="delete_file_my_notes*.txt").click().run()
    assert len(files(ws)) == 2  # asks first
    press(app, "Delete file")
    assert not app.exception and files(ws) == ["guide.txt"]


def test_delete_all_asks_first(team, answers):
    ws, app = team
    press(app, SUMMARY)
    press(app, "Delete all documents")
    assert files(ws)
    press(app, "Delete all")
    assert not app.exception and files(ws) == [] and chats(ws) == []


def test_new_chat_switch_and_delete(team, answers):
    ws, app = team
    assert button(app, "New chat").disabled
    press(app, SUMMARY)
    press(app, "New chat")
    press(app, TOPICS)
    assert [c[0] for c in chats(ws)] == [SUMMARY, TOPICS]
    press(app, SUMMARY)  # its row in the chat list
    assert any(SUMMARY in m.value for m in app.main.markdown)
    press(app, f"Delete chat {SUMMARY}")
    press(app, "Delete chat")
    assert not app.exception and [c[0] for c in chats(ws)] == [TOPICS] and files(ws)


def test_many_chats_can_be_searched(team):
    ws, app = team
    for n in range(20):
        storage.add_message(ws, f"c{n}", {"role": "user", "content": f"Question {n}"})
    rows = [b for b in app.run().button if b.label.startswith("Question")]
    assert len(rows) == 15 and rows[0].label == "Question 19"
    field(app.text_input, "Find a chat").set_value("question 3").run()
    assert [b.label for b in app.button if b.label.startswith("Question")] == ["Question 3"]


def test_question_only_sees_chosen_files(team, answers):
    ws, app = team
    add_file(ws, "my_notes*.txt", "json loads parses *text*")
    app.run().multiselect[0].select("guide.txt").run()
    assert app.chat_input[0].placeholder == "Ask about guide.txt"
    for question in (SUMMARY, "What does json do with python objects here?"):
        app.chat_input[0].set_value(question).run()
        assert not app.exception
        assert "guide.txt" in answers[-1] and "my_notes" not in answers[-1]
    app.chat_input[0].set_value(PAGES).run()
    answer = storage.messages(ws, app.session_state["chat_id"])[-1]
    assert "my_notes" not in answer["content"] and answer["note"] == "Searched only: guide.txt"
    app.multiselect[0].select("my_notes*.txt").run()  # every file is the same as none
    assert app.chat_input[0].placeholder == "Ask about your documents"
    app.multiselect[0].unselect("my_notes*.txt").run()
    storage.remove_file(ws, "guide.txt", "")
    add_file(ws, "third.txt", "third")
    app.run()
    assert not app.exception and app.multiselect[0].value == []


def test_leave_workspace(team):
    ws, app = team
    press(app, "Leave workspace")
    app.button(key="confirm_action").click().run()
    assert "Create a new workspace" in labels(app) and files(ws)


def test_failed_save_loses_nothing(team, monkeypatch):
    ws, app = team
    real = storage._add_passages

    def full_disk(*args):
        real(*args)
        raise OSError("disk full")

    monkeypatch.setattr(storage, "_add_passages", full_disk)
    upload(app, "notes.txt", b"text")
    assert "disk full" in app.exception[0].message and files(ws) == ["guide.txt"]


def test_docker_image_gets_every_module():
    from helpers import ROOT

    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "COPY *.py forms.json minilm.gz ./" in dockerfile and "REQUIRE_LOGIN=1" in dockerfile
    ignored = (ROOT / ".dockerignore").read_text().split()
    assert {".streamlit/secrets.toml", ".streamlit/users.toml", ".streamlit/*.key",
            "rag_store*"} <= set(ignored)
    assert "cryptography" in (ROOT / "requirements.txt").read_text()


def test_themes_define_the_same_readable_colours():
    from ui import _TOKENS

    def luminance(value):
        parts = [int(value[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        parts = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in parts]
        return 0.2126 * parts[0] + 0.7152 * parts[1] + 0.0722 * parts[2]

    def contrast(a, b):
        light, dark = sorted((luminance(a), luminance(b)), reverse=True)
        return (light + 0.05) / (dark + 0.05)

    themes = {name: dict(re.findall(r"--([\w-]+): (#\w{6})", css)) for name, css in _TOKENS.items()}
    assert themes["Dark"].keys() == themes["Light"].keys()
    for name, t in themes.items():
        for text in ("text", "muted", "faint", "accent"):
            for surface in ("bg", "surface", "raised"):
                assert contrast(t[text], t[surface]) >= 4.5, (name, text, surface)
        assert contrast(t["accent"], t["accent-soft"]) >= 4.5, name
        assert contrast(t["danger"], t["danger-soft"]) >= 4.5, name
        assert contrast(t["warn"], t["warn-soft"]) >= 4.5, name
        for shade in ("primary", "primary-hover"):
            assert contrast(t["on-primary"], t[shade]) >= 4.5, (name, shade)
        assert contrast(t["on-mark"], t["mark"]) >= 7, name
        assert contrast("#FFFFFF", t["check"]) >= 4.5, name


def test_sources_highlight_the_question_and_stay_harmless():
    from ui import _marked

    wanted = frozenset(words("When are invoices payable, <script>?"))
    shown = _marked("Invoices (payable) <script>x</script> & 'paid' <img src=x>", wanted)
    assert "<mark>Invoices</mark> (<mark>payable</mark>)" in shown
    assert "<script" not in shown and "<img" not in shown and "&amp;" in shown
    plain = re.sub(r"</?mark>", "", shown)
    assert plain == html.escape("Invoices (payable) <script>x</script> & 'paid' <img src=x>")
    assert _marked("<b>", frozenset()) == "&lt;b&gt;"
    assert "<mark>भुगतान</mark>" in _marked("चालान का भुगतान। अंत", frozenset(words("भुगतान कब?")))


def test_the_sidebar_stays_short(team):
    """Settings live in the menus, not in one long list of buttons."""
    _ws, app = team
    assert {"New chat"} <= {b.label for b in app.sidebar.button}
    assert "Share" in {b.label for b in app.main.button}
    assert "Provider" in {s.label for s in app.main.selectbox}


def test_loading_and_inactive_parts_follow_the_theme():
    """Streamlit draws these for a light page; in dark mode they were black on black."""
    from ui import _CSS

    for part in ('stSpinnerIcon"]', "::placeholder", "input, textarea):disabled", 'stRadioOption"]',
                 'stProgress"]', 'stPopoverButton"]', 'stBaseButton-tertiary"]', "html, body"):
        rules = [rule for rule in _CSS.split("}") if part in rule]
        assert any("var(--" in rule for rule in rules), part
