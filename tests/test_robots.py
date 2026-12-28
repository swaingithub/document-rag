"""Which web pages may be read, and what people are told when they can't."""

import http.server
import threading
import urllib.error

import pytest

import app
import robots

SITE = """User-agent: *
Allow: /
Disallow: /*/api-next
Disallow: /edit/
Disallow: /*/edit/
Disallow: /login
Disallow: /*.zip$
Disallow: /find?q=
"""


@pytest.fixture(autouse=True)
def forget():
    robots._kept.clear()


@pytest.mark.parametrize("path, expected", [
    ("/", True), ("", True), ("/docs/analytics-a-b-testing", True), ("/login", False),
    ("/edit/x", False), ("/docs/edit/x", False), ("/docs/api-next", False), ("/a.zip", False),
    ("/a.zip.html", True), ("/find?q=x", False), ("/find", True), ("/%65dit/x", False),
])
def test_the_most_exact_rule_decides(path, expected):
    assert robots.fits_rules(robots.read_rules(SITE), f"https://x.test{path}") is expected


def test_rules_for_this_app_come_before_those_for_everyone():
    text = "User-agent: other\nUser-agent: DocumentQA\nDisallow: /a\n\nUser-agent: *\nDisallow: /\n"
    rules = robots.read_rules(text)
    assert robots.fits_rules(rules, "https://x.test/b")
    assert not robots.fits_rules(rules, "https://x.test/a")
    assert robots.read_rules("User-agent: *\nDisallow:\n") == [] == robots.read_rules("<html>")
    everyone = robots.read_rules("User-agent: *\nDisallow: /\nAllow: /open\n")
    assert robots.fits_rules(everyone, "https://x.test/open/a")
    assert not robots.fits_rules(everyone, "https://x.test/")


def test_a_slow_pattern_is_no_problem():
    rules = [(False, "/" + "*a" * 5000 + "$")]
    assert robots.fits_rules(rules, "https://x.test/" + "a" * 4999 + "b")


def test_missing_or_broken_rules():
    def answers(code):
        def fetch(url):
            raise urllib.error.HTTPError(url, code, "", {}, None)
        return fetch

    assert robots.allowed("https://none.test/a", answers(404))
    assert robots.allowed("https://refuses.test/a", answers(403))
    assert not robots.allowed("https://broken.test/a", answers(503))
    assert robots.allowed("https://broken.test/a", lambda _u: b"User-agent: *\nAllow: /")
    asked = []
    for path in ("/a", "/b"):
        robots.allowed(f"https://once.test{path}", lambda u: asked.append(u) or b"")
    assert asked == ["https://once.test/robots.txt"]


@pytest.fixture
def site():
    """A site that refuses Python's standard name, like many do."""
    class Site(http.server.BaseHTTPRequestHandler):
        names = set()

        def log_message(self, *args):
            pass

        def do_GET(self):
            name = self.headers.get("User-Agent", "")
            Site.names.add(name)
            body = {
                "/robots.txt": SITE,
                "/docs/a": "<h1>Guide</h1><p>Enough words to be kept as one passage here.</p>"
                           + "".join(f"<a href='/docs/edit/{n}'>x</a>" for n in range(9)),
                "/docs/empty": "<div id=root></div>",
            }.get(self.path)
            code = 403 if name.startswith("Python-urllib") or self.path == "/docs/members" \
                else 200 if body else 404
            self.send_response(code)
            self.send_header("Content-Type", "text/plain" if "robots" in self.path else "text/html")
            self.end_headers()
            self.wfile.write((body or "").encode() if code == 200 else b"")

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Site)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", Site
    server.shutdown()


def test_allowed_pages_are_read_and_forbidden_ones_are_one_message(site):
    address, kind = site
    found, errors = app.read_urls([f"{address}/docs/a"], allow_private=True)
    assert found and "Enough words" in found[0].text
    assert len(errors) == 1 and errors[0].startswith("9 pages of 127.0.0.1")
    assert app.BLOCKED in errors[0] and "Save as PDF" in errors[0]
    assert kind.names == {app.USER_AGENT}  # it never pretends to be a browser


def test_what_people_are_told(site):
    address, _kind = site
    for path, reason, hint in (("members", app.REFUSED, True), ("gone", "doesn't exist", False),
                               ("empty", app.NO_TEXT, True)):
        found, errors = app.read_urls([f"{address}/docs/{path}"], allow_private=True)
        assert not found and len(errors) == 1 and reason in errors[0]
        assert ("Save as PDF" in errors[0]) is hint
