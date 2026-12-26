"""DocuAsk as a web server: the app plus one address that sets a cookie.

    streamlit run server.py

``streamlit run app.py`` works too, only without "Stay signed in": a page
can't set a cookie that its own scripts are unable to read, a server can.
"""

from pathlib import Path

from starlette.requests import Request
from starlette.responses import Response
from starlette.routing import Route
from streamlit.starlette import App

import staying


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


staying.available = True
app = App(Path(__file__).parent / "app.py", routes=[Route("/session", session, methods=["POST"])])
