"""Web pages that list stories: all headlines are kept, menus are not, and news can be listed."""

import http.server
import threading
from types import SimpleNamespace

import pytest
from helpers import chats, space, with_token

import app as docuask
import outline
import plan
import private_ai
import robots
import storage
from text_utils import clean_url, short_url

MENU = "".join(f"<a href='/{w}'>{w}</a> " for w in
               "Edition Subscribe Install Download Trending Bollywood Hollywood Cricket Chess Football".split())
TITLES = [f"Story number {n} is about the town {name}" for n, name in enumerate(
    ("Puri", "Cuttack", "Delhi", "Mumbai", "Kochi", "Pune", "Surat", "Agra", "Patna", "Ranchi",
     "Jaipur", "Indore", "Nagpur", "Kanpur"), start=1)]


def page(titles):
    stories = "".join(
        f"<h3><a href='/s{n}'>{title}</a></h3>"
        + ("<p>It rained in the town. Asha Rao</p>" if n % 2 else "<p>Asha Rao</p>")
        for n, title in enumerate(titles))
    return f"<title>The Town Paper</title><div>{MENU}</div>{stories}<h4>Follow us</h4><p>{MENU}</p>"


@pytest.fixture
def paper(monkeypatch):
    robots._kept.clear()
    monkeypatch.setattr(docuask, "CRAWL_DELAY", 0)
    monkeypatch.setattr(docuask, "is_public_url", lambda _url: True)

    class Handler(http.server.BaseHTTPRequestHandler):
        titles = TITLES

        def log_message(self, *_args):
            pass

        def do_GET(self):
            found = self.path.startswith("/today")
            self.send_response(200 if found else 404)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(page(Handler.titles).encode() if found else b"")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Handler.home = f"http://127.0.0.1:{server.server_address[1]}"
    yield Handler
    server.shutdown()


def read(paper, address="/today?utm_source=x&gbraid=1&id=7"):
    found, errors = docuask.read_pages([paper.home + address], 1, True, site=docuask.Site())
    assert not errors
    return found


def test_every_headline_is_kept_and_no_menu(paper):
    found = read(paper)
    assert [c.section for c in found] == TITLES
    assert not any("Bollywood" in c.text for c in found)
    assert {c.url for c in found} == {f"{paper.home}/today?id=7"}


def test_the_stories_with_what_they_say(paper):
    found = outline.structures(read(paper), {"The Town Paper": "28 December"})
    assert found[0].count == "14 headlines" and [t for t, _text in found[0].parts] == TITLES
    assert found[0].parts[1][1] == "It rained in the town."  # without the author
    assert found[0].parts[0][1] == ""  # there is only an author
    several = outline.as_passages(found, piece=300)
    assert [chunk.chunk_id for chunk in several] == list(range(len(several))) and len(several) > 2
    text = outline.as_passages(found)[0].text
    assert text.startswith("Read on: 28 December\nParts: 14 headlines\n- Story number 1")
    assert "as it was on 28 December" in outline.counts(found)


def test_what_a_small_ai_says_about_the_news_is_checked(paper):
    found = outline.structures(read(paper), {})
    passages = [(chunk, 1.0) for chunk in outline.as_passages(found)]
    job = private_ai.prepare("What is new?", "What is new?", passages, [], summary=True,
                             detailed=True, form="overview", facts=outline.counts(found))
    answer = private_ai.finish(job, f"15\n- {TITLES[2]}\n- The mayor of Goa flew to the moon\n"
                                    "There are 15 stories.\n14 headlines")
    assert "**14 headlines**" in answer and f"- {TITLES[2]}" in answer
    assert "moon" not in answer and "15" not in answer and answer.count("14 headlines") == 1
    assert private_ai.finish(job, "") == job["facts"]


def test_news_in_the_app(paper, answers, monkeypatch):
    monkeypatch.setattr(plan, "form_of", lambda _question, _index=None: "overview")
    ws, token = space(docs=False)
    storage.add_files(ws, [("The Town Paper", read(paper))], "")
    window = with_token(ws, token)
    window.chat_input[0].set_value("whats the todays news?").run()
    assert not window.exception and not answers  # without a key, the stories as they are
    assert "**14 headlines**" in chats(ws)[0][1] and TITLES[13] in chats(ws)[0][1]

    assert window.button(key="update_file_The Town Paper")


def test_a_page_is_read_again_on_a_new_day(paper, monkeypatch):
    ws, _token = space(docs=False)
    storage.add_files(ws, [("The Town Paper", read(paper))], "")
    real, told = docuask.read_pages, []
    visit = SimpleNamespace(space=storage.workspace(ws), name="", accounts=False)
    monkeypatch.setattr(docuask, "read_pages", lambda urls, n, **o: real(urls, n, True, **o))
    monkeypatch.setattr(docuask.sharing, "allowed", lambda _action: visit)
    monkeypatch.setattr(docuask, "notify", lambda text, **_o: told.append(text))

    def update():
        docuask._update_web_page("The Town Paper", f"{paper.home}/today?id=7")
        return [c.section for c in storage.library(storage.workspace(ws)).chunks]

    assert update() == TITLES and "changed" in told[-1]
    paper.titles = ["A completely new story about the sea", *TITLES[:5]]
    assert update() == paper.titles and "up to date" in told[-1]
    paper.titles = []  # nothing to read: the old page stays
    assert len(update()) == 6 and "was not updated" in told[-1]


def test_addresses_are_shown_without_tracking():
    long = ("https://www.example.com/a/b/?utm_source=google&utm_medium=cpc&gad_source=1&id=3"
            "&gbraid=0AAA&fbclid=x")
    assert clean_url(long) == "https://www.example.com/a/b/?id=3"
    assert clean_url("https://example.com/a?") == "https://example.com/a"
    assert clean_url("https://example.com/a#top") == "https://example.com/a#top"
    assert short_url(long) == "example.com/a/b" and len(short_url("https://e.com/" + "x" * 99)) == 60
    assert docuask.page_key(long) == docuask.page_key("https://example.com/a/b?id=3")
