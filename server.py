"""DocuAsk as a web server: the app, an address that sets a cookie, and files.

    streamlit run server.py

``streamlit run app.py`` works too, only without "Stay signed in": a page
can't set a cookie that its own scripts are unable to read, a server can.
"Private AI" needs this file as well: it hands out the program that runs in
the visitor's browser. So does using the app without an account: the browser
keeps the documents, and this file passes them on.
"""

import json
import threading
import time
from pathlib import Path
from urllib.parse import unquote

import streamlit
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from streamlit.starlette import App

import here
import meaning
import mind
import plan
import private_ai
import retrieval
import staying
import storage
from telemetry import get_logger


async def session(request: Request) -> Response:
    """Swap the one-time code a page got at sign-in for the cookie."""
    # Other sites can't send this header, so they can't sign anyone in here.
    if request.headers.get("x-docuask") != "1":
        return Response(status_code=403)
    token = staying.redeem((await request.body())[:200].decode("ascii", "ignore"))
    if token is None:
        return Response(status_code=403)
    secure = "https" in (request.url.scheme, request.headers.get("x-forwarded-proto", ""))
    response = Response(status_code=204, headers={"Cache-Control": "no-store"})
    response.set_cookie(
        staying.COOKIE, token, max_age=int(staying.SECONDS), httponly=True, secure=secure,
        samesite="lax",
    )
    return response


async def web_file(request: Request) -> Response:
    found = private_ai.web_file(request.path_params["name"])
    if found is None:
        return Response(status_code=404)
    return Response(found[0], headers=found[1])


# The first thing a visitor sees, until the app has drawn its own page over it.
WAITING = """<style>
#hello{position:fixed;inset:0;z-index:9;background:#fff;color:#151715;font:17px/1.5 system-ui,sans-serif;transition:opacity .15s}
#hello div{box-sizing:border-box;max-width:440px;margin:0 auto;padding:calc(14vh + 48px) 24px 0}
#hello h1{font:600 clamp(29px,4vw,40px)/1.12 'Source Serif',Charter,Georgia,serif;letter-spacing:-.02em;margin:0 0 8px}
#hello p{margin:0;color:#5b605b}
@media(min-width:641px){#hello{right:50%}#hello+i{position:fixed;inset:0 0 0 50%;background:#ffe55c;z-index:8}}
</style>
<div id="hello" role="status"><div><h1>Ask your documents</h1><p>Opening DocuAsk …</p></div></div><i aria-hidden="true"></i>
<script>
(() => {
  const gone = () => {
    watch.disconnect();
    for (const one of [document.querySelector("#hello + i"), document.getElementById("hello")]) one?.remove();
  };
  const watch = new MutationObserver(() => {
    if (document.querySelector('[data-testid="stMainBlockContainer"]')?.innerText.trim()) gone();
  });
  watch.observe(document.documentElement, { childList: true, subtree: true });
  setTimeout(gone, 15000); // whatever happens, it never hides the app
})();
</script>"""
ABOUT = "Add files, ask questions and get answers with page references. No account needed."


def front_page() -> bytes:
    """Streamlit's page with a name, a description, and something to read at once."""
    page = (Path(streamlit.__file__).parent / "static" / "index.html").read_text("utf-8")
    page = page.replace("<title>Streamlit</title>", (
        "<title>DocuAsk: ask your documents</title>"
        f'<meta name="description" content="{ABOUT}">'
        '<meta property="og:title" content="DocuAsk: ask your documents">'
        f'<meta property="og:description" content="{ABOUT}">'), 1)
    return page.replace("<body>", f"<body>{WAITING}", 1).encode()


async def front(request: Request) -> Response:
    page = FRONT if not request.query_params else FRONT_PLAIN
    return Response(page, media_type="text/html; charset=utf-8",
                    headers={"Cache-Control": "no-cache"})


async def paused(_request: Request) -> Response:
    """Shown instead of a forgotten window. It has no connection to this server."""
    return Response(staying.PAUSED_PAGE.read_bytes(), media_type="text/html; charset=utf-8",
                    headers={"Cache-Control": "no-cache", "X-Frame-Options": "DENY"})


async def here_copy(request: Request) -> Response:
    """The sealed workspace of someone without an account, for their browser."""
    found = None
    if request.headers.get("x-docuask") == "1":
        found = await run_in_threadpool(storage.sealed_copy, request.path_params["code"])
    if found is None:
        return Response(status_code=404)
    return Response(found[0], media_type="application/octet-stream", headers={
        "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "X-Version": found[1]})


async def _body(request: Request, kind: str) -> bytes | None:
    """What was sent, or None when it doesn't fit into the memory right now."""
    try:
        size = int(request.headers.get("content-length", ""))
    except ValueError:
        return None
    if not here.room_for(size, "text" if kind == "copy" else kind):
        return None
    blob = bytearray()
    async for part in request.stream():
        blob += part
        if len(blob) > size:
            return None
    return bytes(blob)


async def here_file(request: Request) -> Response:
    """A file, or the text the browser read in it, for a page that may add files."""
    code, kind = request.path_params["code"], request.headers.get("x-kind", "")
    if (request.headers.get("x-docuask") != "1" or not here.knows(code)
            or kind not in ("text", "file")):
        return Response(status_code=403)
    name = Path(unquote(request.headers.get("x-name", ""))[:300]).name or "document"
    data = await _body(request, kind)
    answer = {"error": here.NO_ROOM} if data is None else {
        "ticket": here.keep_file(code, name, kind, data)}
    return JSONResponse(answer, headers={"Cache-Control": "no-store"})


async def pdf_file(request: Request) -> Response:
    found = here.pdf_file(request.path_params["name"])
    return Response(found[0], headers=found[1]) if found else Response(status_code=404)


async def here_open(request: Request) -> Response:
    """Take such a copy back in, for a page that shows the ticket it gets."""
    if request.headers.get("x-docuask") != "1":  # as another site would
        return Response(status_code=403)
    blob = await _body(request, "copy")
    if blob is None:
        return JSONResponse({"error": "Many people are using the app right now. Try again in a "
                                      "few minutes. Your documents are still in this browser."})
    try:
        answer = {"ticket": await run_in_threadpool(here.take_in, blob)}
    except storage.StorageError as exc:
        answer = {"error": str(exc), "moved": isinstance(exc, storage.Moved)}
    return JSONResponse(answer, headers={"Cache-Control": "no-store"})


def get_ready() -> None:
    """Before the first question, not while someone waits for its answer."""
    began = time.monotonic()
    meaning.warm_up()
    plan.reader()
    ready = time.monotonic()
    # The example is read here, so that whoever tries it first doesn't wait.
    example = json.loads((private_ai.WEB / "example.json").read_text("utf-8"))
    lines = [line for page in example["pages"] for line in retrieval._lines(page)]
    mind.closeness(example["ask"][0], lines)
    use = storage.memory()
    get_logger().info(
        "search ready after %.1f s, search AI read %d lines in %.1f s, memory %s",
        ready - began, len(lines), time.monotonic() - ready,
        f"{use[0] / 1e6:.0f} of {use[1] / 1e6:.0f} MB" if use else "without a limit")


threading.Thread(target=get_ready, daemon=True).start()
mind.free_memory = storage.free_memory
staying.available = private_ai.available = here.available = True
FRONT = front_page()
FRONT_PLAIN = FRONT.replace(WAITING.encode(), b"")  # a link leads to a workspace, not to this page
app = App(Path(__file__).parent / "app.py", routes=[
    Route("/", front),
    Route("/session", session, methods=["POST"]),
    Route("/private-ai/{name}", web_file),
    Route("/paused", paused),
    Route("/here", here_open, methods=["POST"]),
    Route("/here/file/{code}", here_file, methods=["POST"]),
    Route("/here/{code}", here_copy),
    Route("/pdf/{name}", pdf_file),
])
