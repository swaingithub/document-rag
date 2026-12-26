import http.server
import threading
from contextlib import nullcontext
from functools import partial

import app
from storage import AppState


def test_ssrf_guard():
    assert app.is_public_url("http://127.0.0.1:8000") is False
    assert app.is_public_url("http://localhost:8000") is False
    assert app.is_public_url("file:///etc/passwd") is False


def test_html_parser_extracts_sections_and_links():
    parser = app.DocsHTMLParser()
    parser.feed(
        "<html><head><title>Docs</title></head><body>"
        "<nav>Navigation junk</nav>"
        "<h1>Introduction</h1><p>Hello world from the docs.</p>"
        "<a href='next.html'>Next</a>"
        "</body></html>"
    )
    parser.close()
    assert parser.title == "Docs"
    assert [heading for heading, _ in parser.sections] == ["Introduction"]
    assert "Navigation junk" not in parser.sections[0][1]
    assert "next.html" in parser.links


def test_local_crawl(tmp_path, monkeypatch):
    (tmp_path / "index.html").write_text(
        "<html><head><title>Index</title></head><body>"
        "<h1>Intro</h1><p>Welcome to the Adam optimizer documentation page.</p>"
        "<a href='guide.html'>Guide</a></body></html>"
    )
    (tmp_path / "guide.html").write_text(
        "<html><head><title>Guide</title></head><body>"
        "<h1>Setup</h1><p>Install the package and configure the learning rate properly.</p>"
        "</body></html>"
    )

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(
        ("127.0.0.1", 0), partial(Quiet, directory=str(tmp_path))
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()

    state = AppState()
    monkeypatch.setattr(app, "editing", lambda: nullcontext(state))
    try:
        added, errors = app.index_urls(
            [f"http://127.0.0.1:{server.server_address[1]}/index.html"],
            max_pages=5,
            allow_private=True,
        )
    finally:
        server.shutdown()

    assert added > 0
    assert not errors
    urls = {chunk.url for chunk in state.chunks}
    assert any(url.endswith("/index.html") for url in urls)
    assert any(url.endswith("/guide.html") for url in urls)
