"""Adding a website bit by bit: going on where it stopped, sections, progress."""

import http.server
import threading

import pytest

import app
import robots
import storage
from app import Site, page_key, read_urls
from helpers import field, labels, press, space, with_token

PAGES = ["/", "/docs/a", "/docs/b", "/docs/c", "/docs/deep/d", "/api/x", "/api/y", "/login"]


@pytest.fixture
def website(monkeypatch):
    """A small site. ``with_map``: whether it lists its own pages."""
    robots._kept.clear()
    monkeypatch.setattr(app, "CRAWL_DELAY", 0)

    class Handler(http.server.BaseHTTPRequestHandler):
        with_map, asked, empty, broken = True, [], set(), set()

        def log_message(self, *args):
            pass

        def do_GET(self):
            home, path = f"http://{self.headers['Host']}", self.path
            code, kind, body = 404, "text/html", ""
            if path == "/robots.txt":
                code, kind, body = 200, "text/plain", "User-agent: *\nDisallow: /login"
            elif path == "/sitemap.xml" and Handler.with_map:
                code, kind = 200, "application/xml"
                body = "<urlset>" + "".join(f"<url><loc>{home}{p}</loc></url>" for p in PAGES) + "</urlset>"
            elif path in Handler.broken:
                Handler.asked.append(path)
            elif path in PAGES:
                Handler.asked.append(path)
                following = PAGES[(PAGES.index(path) + 1) % len(PAGES)]
                words = "" if path in Handler.empty else f"This page is about {path} and has enough words."
                code, body = 200, (f"<title>Page {path}</title><h1>About</h1><p>{words}</p>"
                                   f"<a href='{following}'>next</a>")
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.end_headers()
            self.wfile.write(body.encode())

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    Handler.home = f"http://127.0.0.1:{server.server_address[1]}"
    yield Handler
    server.shutdown()


def go_on(website, have, site, pages=3, **options):
    website.asked.clear()
    found, errors = read_urls([f"{website.home}/"], pages, True, have=frozenset(have), site=site, **options)
    have |= {page_key(c.url) for c in found}
    return list(website.asked), errors


@pytest.mark.parametrize("with_map", [True, False])
@pytest.mark.parametrize("new_session", [True, False])
def test_it_goes_on_where_it_stopped(website, with_map, new_session):
    website.with_map = with_map
    have, site, read = set(), Site(), []
    for _ in range(3):
        if new_session:
            site = Site()
        before = set(have)
        go_on(website, have, site)
        read.append(len(have - before))
    assert read == [3, 3, 1]  # /login is forbidden
    assert {k.partition("/")[2] for k in have} == {p.strip("/") for p in PAGES} - {"login"}
    asked, _errors = go_on(website, have, site)
    assert "/login" not in asked and (not asked or not with_map)


def test_pages_we_have_are_not_opened_again(website):
    have, site = set(), Site()
    first, _ = go_on(website, have, site)
    second, _ = go_on(website, have, site)
    assert not set(first) & set(second)


def test_pages_without_text_or_that_are_gone_do_not_stop_it(website):
    website.empty, website.broken = {"/", "/docs/a"}, {"/docs/b"}
    have, site = set(), Site()
    asked, errors = go_on(website, have, site)
    assert asked == ["/", "/docs/a", "/docs/b"] and not have and errors
    asked, _ = go_on(website, have, site)
    assert asked == ["/docs/c", "/docs/deep/d", "/api/x"]


@pytest.fixture
def adding(website, monkeypatch):
    """``add(pages)`` as the button does it, into a real workspace."""
    from types import SimpleNamespace

    ws, _token = space()
    visit = SimpleNamespace(space=storage.workspace(ws), name="Ada", here=False)
    real = app.read_pages
    monkeypatch.setattr(app, "SAVE_EVERY", 2)
    monkeypatch.setattr(app, "read_pages", lambda urls, n, **o: real(urls, n, True, **o))
    monkeypatch.setattr(app.sharing, "allowed", lambda _action: visit)
    monkeypatch.setattr(app, "page_limit", lambda _visit: None)

    def saved():
        return {c.url.removeprefix(website.home) for c in storage.library(storage.workspace(ws)).chunks if c.url}

    def add(pages, on_progress=lambda _d, _o: None, site=None):
        website.asked.clear()
        have = frozenset(page_key(website.home + path) for path in saved())
        return app.add_web_pages(
            [f"{website.home}/"], pages, have, site or Site(), [], on_progress)

    return SimpleNamespace(add=add, saved=saved, site=website)


@pytest.mark.parametrize("with_map", [True, False])
def test_a_click_while_reading_loses_little(adding, with_map):
    adding.site.with_map = with_map

    def clicked(done, _of):
        if done == 6:
            raise KeyboardInterrupt  # how Streamlit ends a run

    with pytest.raises(KeyboardInterrupt):
        adding.add(7, clicked)
    assert len(adding.saved()) == 4
    steps = []
    added, errors, _ = adding.add(10, lambda done, of: steps.append((done, of)))
    assert added == 3 and len(adding.saved()) == 7
    assert steps == [(n, 10) for n in (1, 2, 3)]
    assert len(errors) == 1 and app.BLOCKED in errors[0]  # /login, once
    assert adding.add(10)[0] == 0


def test_no_page_is_opened_twice_in_one_go(adding):
    adding.site.with_map = False
    adding.site.broken = {"/docs/c"}  # ends the chain of links
    _added, errors, _ = adding.add(10)
    assert len(adding.site.asked) == len(set(adding.site.asked)) == 4
    assert len(errors) == 1 and "doesn't exist" in errors[0]


def test_a_full_workspace_ends_it(adding, monkeypatch):
    monkeypatch.setattr(app, "page_limit", lambda _visit: 4)  # one is the first document
    added, errors, _ = adding.add(7)
    assert added == 3 and len(errors) == 1 and "3 of" not in errors[0] and "4 of its 4" in errors[0]
    assert len(adding.site.asked) == 4


def test_only_the_chosen_section(website):
    site = Site()
    app.look_at_site([f"{website.home}/"], site, True)
    host = website.home.removeprefix("http://")
    assert site.sections() == {f"{host}/": 2, f"{host}/docs/": 4, f"{host}/api/": 2}
    asked, _ = go_on(website, set(), site, 10, sections=[f"{host}/api/"])
    assert asked == ["/api/x", "/api/y"]
    asked, _ = go_on(website, set(), Site(), 10, sections=[f"{host}/"])
    assert asked == ["/"]  # not the whole site


def test_progress_is_reported(website):
    steps = []
    read_urls([f"{website.home}/"], 3, True, on_progress=lambda done, of: steps.append((done, of)))
    assert steps == [(1, 3), (2, 3), (3, 3)]


def test_the_same_page_under_other_addresses():
    assert len({page_key(u) for u in ("https://x.test/a", "https://www.x.test/a/", "http://X.test/a#top")}) == 1
    assert page_key("https://x.test/a") != page_key("https://x.test/a?p=2")


def test_the_form_shows_what_is_left(website, monkeypatch):
    ws, token = space()
    window = with_token(ws, token)
    assert "See what's on the site" in labels(window)
    known = Site()
    for path in PAGES:
        known.add(f"https://site.test{path}")
    known.mapped.add("site.test/")
    storage.add_passages(ws, [app.Chunk("Some text", "A", 1, url="https://site.test/docs/a")], "")
    window.text_area[0].set_value("https://site.test/").run()
    window.session_state["_site"] = known
    window.run()
    assert any("1 of 8 pages added. 7 left to read." in c.value for c in window.caption)
    sections = field(window.multiselect, "Sections")
    assert sections.options == ["/docs/ (4)", "Main pages (2)", "/api/ (2)"]
    sections.select("/docs/ (4)").run()
    assert any("1 of 4 pages added. 3 left to read." in c.value for c in window.caption)
    for path in ("/docs/new", "/docs/deep/new", "/more/z", *(f"/api/{n}" for n in range(9))):
        known.add(f"https://site.test{path}")  # found through links
    window.run()
    assert field(window.multiselect, "Sections").value == ["site.test/docs/"]  # still chosen
    assert any("1 of 6 pages added" in c.value for c in window.caption)
    window.text_area[0].set_value("https://other.test/").run()
    assert not any("pages added" in c.value for c in window.caption)


def test_a_full_workspace_is_one_message(monkeypatch):
    ws, token = space()
    visit = type("Visit", (), {"space": storage.workspace(ws), "here": False})()
    monkeypatch.setattr(app, "page_limit", lambda _visit: 1)
    assert len(app.refusals({f"Page {n}": 2 for n in range(40)}, visit)) == 1
    assert len(app.refusals({"One": 2, "Two": 2}, visit)) == 2
