"""DocuAsk as a web server: the app, an address that sets a cookie, and files.

    streamlit run server.py

``streamlit run app.py`` works too, only without "Stay signed in": a page
can't set a cookie that its own scripts are unable to read, a server can.
"Private AI" needs this file as well: it hands out the program that runs in
the visitor's browser. So does using the app without an account: the browser
keeps the documents, and this file passes them on.
"""

import threading
import time
from pathlib import Path
from urllib.parse import unquote

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route
from streamlit.starlette import App

import here
import meaning
import plan
import private_ai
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
    get_logger().info("search ready after %.1f s", time.monotonic() - began)


threading.Thread(target=get_ready, daemon=True).start()
staying.available = private_ai.available = here.available = True
app = App(Path(__file__).parent / "app.py", routes=[
    Route("/session", session, methods=["POST"]),
    Route("/private-ai/{name}", web_file),
    Route("/paused", paused),
    Route("/here", here_open, methods=["POST"]),
    Route("/here/file/{code}", here_file, methods=["POST"]),
    Route("/here/{code}", here_copy),
    Route("/pdf/{name}", pdf_file),
])
