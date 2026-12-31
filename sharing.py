"""Who is here and what they may do: opening, sharing and settings screens."""

from __future__ import annotations

import html
import re
import secrets
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo

import streamlit as st

import here
import privacy
import staying
import storage
from auth import (
    EDITOR, GUEST, OWNER, VIEWER, TooManyAttempts, User, can, hash_password, load_users,
    login_required, may_create, password_problem, sign_in, user_key, username_problem,
)
from llm import PROVIDERS, STRICT, check_connection
from storage import StorageError, Workspace
from ui import (
    confirm, dialog, format_token, notify, plain, render_brand, render_proof, render_welcome,
    show_copyable,
)


# ---------------------------------------------------------------------------
# The visit: worked out again from the database on every use, never remembered
# ---------------------------------------------------------------------------

@dataclass
class Visit:
    user: User | None = None  # signed in
    space: Workspace | None = None
    role: str | None = None  # in this workspace; None means no access
    accounts: bool = False  # whether this app uses accounts at all

    @property
    def name(self) -> str:
        """Shown next to questions and in the history."""
        if self.user:
            return self.user.username
        if self.here:
            return ""
        typed = storage.clean_name(st.session_state.get("display_name", ""), 30)
        if not self.accounts:
            return typed
        return f"{typed} (guest)" if typed else "Guest"

    @property
    def here(self) -> bool:
        """Whether this workspace is saved only in the visitor's browser."""
        return self.space is not None and self.space.here

    @property
    def admin(self) -> bool:
        """Looks after the whole app. Needs an account: a token is one workspace's."""
        return self.user is not None and self.user.role == "admin"

    @property
    def key(self) -> str:
        return user_key(self.user.username) if self.user else ""


TRYING = "without an account"  # who asked, for everyone's daily questions


def all_accounts() -> dict[str, User]:
    return {**storage.accounts(), **load_users()}  # the settings win


def _proof(user: User) -> str:
    """Changes with the password, which signs the other windows out."""
    return user.password_hash[-16:]


def current_visit() -> Visit:
    accounts = all_accounts()
    visit = Visit(accounts=bool(accounts) or login_required())
    signed_in = st.session_state.get("auth_user")
    if signed_in:
        user = accounts.get(user_key(signed_in["username"]))
        if user and _proof(user) == signed_in["proof"]:
            visit.user = user
    if not st.session_state.get("workspace_id"):
        return visit
    visit.space = space = storage.workspace(st.session_state["workspace_id"])
    if space is None:
        return visit
    token = st.session_state.get("workspace_token")
    has_token = bool(token) and storage.hash_token(token) == space.token_hash
    if not visit.accounts or space.here:
        visit.role = OWNER if has_token else None
        return visit
    if visit.user:
        visit.role = storage.role_of(space.id, visit.user.username)
    if visit.role is None and has_token and space.link_on:
        visit.role = GUEST
    return visit


def allowed(action: str) -> Visit | None:
    """The visit when it may do this right now, else None after saying so.

    Call it where the change happens: rights can be taken away while a window
    is open or a file is being read.
    """
    visit = current_visit()
    if visit.space is not None and can(visit.role, action):
        return visit
    st.error("You no longer have the right to do this. Refresh the page.")
    return None


def remember_user(user: User) -> None:
    st.session_state["auth_user"] = {"username": user.username, "proof": _proof(user)}
    if st.session_state.pop("_stay", False):
        token = storage.start_session(user.username, _proof(user), staying.SECONDS)
        st.session_state["_cookie_code"] = staying.one_time_code(token)
        st.session_state["_session_token"] = token


def recognise() -> None:
    """Sign in a returning browser, and open the workspace in its address."""
    chat = st.query_params.get("c")
    if chat:  # back from the paused page
        del st.query_params["c"]
        if re.fullmatch("[0-9a-f]{8}", chat):
            st.session_state["_chat_before"] = chat
    if not st.session_state.get("_greeted"):
        st.session_state["_greeted"] = True
        token = staying.token()
        found = storage.find_session(token) if token else None
        user = all_accounts().get(found[0]) if found else None
        if user and _proof(user) == found[1] and not st.session_state.get("auth_user"):
            st.session_state["auth_user"] = {"username": user.username, "proof": found[1]}
            st.session_state["_session_token"] = token
    if st.session_state.get("workspace_id"):
        return
    code = st.query_params.get("guest")
    if code:
        _follow_guest_link(code)
        return
    if "here" in st.query_params and here.available:
        st.session_state["_open_here"] = True
        return
    wanted = st.query_params.get("w")
    if wanted:
        user = current_visit().user
        if user and storage.role_of(wanted, user.username):
            st.session_state["workspace_id"] = wanted
            st.session_state["workspace_token"] = ""


def _follow_guest_link(code: str) -> None:
    """Open the workspace of a guest link. The link stays in the address, so a
    refresh opens it again. What a guest may do is decided in ``current_visit``.
    """
    try:
        token = storage.normalize_workspace_token(code)
        space = storage.find_by_token(token)
    except ValueError:
        space = None
    if space and current_visit().accounts:  # without accounts the token gives every right
        st.session_state["workspace_id"] = space.id
        st.session_state["workspace_token"] = token
        if current_visit().role:
            return
        del st.session_state["workspace_id"], st.session_state["workspace_token"]
    st.query_params.clear()
    st.session_state["_gate_note"] = ("This guest link doesn't work any more. "
                                      "Ask the person who sent it for a new one.")


def sign_out() -> None:
    token = st.session_state.get("_session_token")
    if token:
        storage.end_session(token)
    # Forget everything: someone else may sign in from this window next.
    kept = here.saved()
    st.session_state.clear()
    st.session_state["_greeted"] = True
    st.session_state["_here_saved"] = kept
    st.query_params.clear()
    st.rerun()


def enter(workspace_id: str, token: str = "", *, same_chat: bool = False) -> None:
    st.session_state["workspace_id"] = workspace_id
    st.session_state["workspace_token"] = token
    if not same_chat:
        st.session_state.pop("chat_id", None)
    st.query_params.clear()
    space = storage.workspace(workspace_id)
    if space and space.here:
        st.session_state["_here"] = workspace_id
        st.query_params["here"] = "1"  # a refresh opens the copy in the browser
    else:
        st.session_state.pop("_here", None)
        st.query_params["w"] = workspace_id  # opens it again after a refresh, for its people
    st.rerun()


def leave() -> None:
    for key in ("workspace_id", "workspace_token", "chat_id", "_new_token", "_here"):
        st.session_state.pop(key, None)
    st.query_params.clear()
    st.rerun()


# ---------------------------------------------------------------------------
# Who is online (kept in memory: the app runs as one process)
# ---------------------------------------------------------------------------

_online: dict[str, dict[str, tuple[str, float]]] = {}
_online_lock = threading.Lock()
ONLINE_SECONDS = 15.0


def check_in(workspace_id: str, visitor: str, name: str) -> list[str]:
    """Note that a window is open; returns the names in the other windows."""
    moment = time.monotonic()
    with _online_lock:
        here = _online.setdefault(workspace_id, {})
        here[visitor] = (name, moment)
        for other in [v for v, (_n, seen) in here.items() if moment - seen > ONLINE_SECONDS]:
            del here[other]
        return sorted(name for v, (name, _seen) in here.items() if v != visitor)


def _online_line(others: list[str], me: str) -> str:
    counts: dict[str, int] = {}
    for name in others:
        if name != me or me in ("", "Guest"):
            counts[name] = counts.get(name, 0) + 1
    if not counts:
        return "Only you are here now"
    names = []
    for name, number in counts.items():
        if name in ("", "Guest"):
            word = "guest" if name else "other window"
            names.append(f"{number} {word}{'' if number == 1 else 's'}")
        else:
            names.append(name)
    more = len(names) - 4
    return "Here now: you, " + ", ".join(names[:4]) + (f" and {more} more" if more > 0 else "")


LIST_SECONDS = 15.0


@st.fragment(run_every=3)
def live(workspace_id: str, chat_id: str, seen: tuple, drawn: float, name: str) -> None:
    """Show who is here, and redraw the page when someone changed something.

    ``seen`` is the signal this page was drawn with. Other people's new chats
    can wait a little: redrawing every window for each of them would slow a
    busy workspace down.
    """
    others = check_in(workspace_id, st.session_state["visitor"], name)
    if copy := storage.here_copy(workspace_id):
        _save_in_browser(workspace_id, *copy)
    else:
        st.html(f'<div class="online"><span></span>{html.escape(_online_line(others, name))}</div>')
    current = storage.signal(workspace_id, chat_id)
    if not st.session_state.get("_dialog_open") and _should_redraw(current, seen, drawn):
        st.rerun(scope="app")


def _save_in_browser(workspace_id: str, code: str, version: str) -> None:
    news = here.ask_browser("save", workspace_id, code, version).get("kind")
    if news in ("unsaved", "saved"):
        st.session_state["_here_unsaved"] = news == "unsaved"
    st.session_state["_here_saved"] = True
    if st.session_state.get("_here_unsaved"):
        st.warning("Your browser doesn't let the app save anything, for example in a private "
                   "window. Your documents are gone when you close this page.")
    else:
        st.html('<div class="online"><span></span>Saved in this browser</div>')


def _should_redraw(current: tuple | None, seen: tuple, drawn: float) -> bool:
    if current is None or current[:2] != seen[:2]:
        return True
    return current != seen and time.monotonic() - drawn > LIST_SECONDS


def when(moment: float, pattern: str = "%d %b, %H:%M") -> str:
    """A time as the visitor's own clock shows it."""
    try:
        zone = ZoneInfo(st.context.timezone)
    except Exception:
        zone = None
    return datetime.fromtimestamp(moment, zone).strftime(pattern).lstrip("0")


def day(moment: float) -> str:
    return when(moment, "%d %B %Y")


# ---------------------------------------------------------------------------
# Signing in and opening a workspace
# ---------------------------------------------------------------------------

def _check_password(username: str, password: str) -> User | None:
    """The user, or None after showing what is wrong."""
    try:
        user = sign_in(all_accounts(), username, password)
    except TooManyAttempts as exc:
        st.error(f"Too many tries. Wait {exc.minutes} "
                 f"minute{'' if exc.minutes == 1 else 's'}, then try again.")
        return None
    if user is None:
        st.error("Wrong username or password.")
    return user


def _stay_box() -> None:
    if staying.available:
        st.session_state["_stay"] = st.checkbox(
            f"Stay signed in for {staying.DAYS} days",
            help="Only on your own device. Signing out or changing your password ends it.",
        )


def _sign_in_form() -> User | None:
    with st.form("login_form", border=False):
        username = st.text_input("Username", autocomplete="username")
        password = st.text_input("Password", type="password", autocomplete="current-password")
        _stay_box()
        submitted = st.form_submit_button("Sign in", type="primary", width="stretch")
    return _check_password(username, password) if submitted else None


def _new_account_form(role: str, action: str) -> User | None:
    """A checked new account, not saved yet."""
    with st.form("account_form", border=False):
        username = st.text_input("Choose a username", autocomplete="username").strip()
        password = st.text_input(
            "Choose a password", type="password", autocomplete="new-password",
            placeholder="At least 12 characters", help="A few unrelated words work well.",
        )
        again = st.text_input("Same password again", type="password", autocomplete="new-password")
        _stay_box()
        submitted = st.form_submit_button(action, type="primary", width="stretch")
    if not submitted:
        return None
    problem = username_problem(username) or password_problem(password)
    if not problem and password != again:
        problem = "The two passwords are different."
    if not problem and user_key(username) in all_accounts():
        problem = "This username is taken. Choose another one."
    if problem:
        st.error(problem)
        return None
    return User(username, hash_password(password), role)


@dialog("Sign in")
def sign_in_dialog(reason: str, then: str = "") -> None:
    """Sign in without leaving the page. ``then`` is what to go on with."""
    st.write(reason)
    user = _sign_in_form()
    if user:
        remember_user(user)
        st.session_state["_after_sign_in"] = then
        st.rerun()


@dialog("Create a workspace")
def _start_dialog() -> None:
    """For someone without an account who wants a workspace of their own."""
    st.write("You need an account to create a workspace that is saved online.")
    user = _account_tabs()
    if user:
        remember_user(user)
        st.session_state["_after_sign_in"] = "create"
        st.rerun()


@dialog("Save your workspace online")
def _keep_dialog() -> None:
    """Move a workspace from the browser into an account, to share it."""
    visit = current_visit()
    if not visit.here or visit.role != OWNER:
        st.error("Refresh the page and try again.")
        return
    st.write("To share it, or to open it on your other devices, save it in an account. "
             "Your documents and chats move with you.")
    user = visit.user
    if user is None:
        user = _account_tabs()
        if user is None:
            return
        remember_user(user)
        user = all_accounts()[user_key(user.username)]
    elif not st.button("Save online", type="primary", width="stretch"):
        return
    problem = _no_right_to_create(user)
    if problem:
        st.error(problem)
        return
    try:
        storage.move_to_account(visit.space.id, user.username, _limits_of(user))
    except StorageError as exc:
        st.error(str(exc))
        return
    _forget_here(visit.space.id)
    notify("Saved in your account. Now you can share it.")
    enter(visit.space.id, same_chat=True)


def _forget_here(workspace_id: str) -> None:
    """Have the browser delete its copy, on the next page it draws."""
    st.session_state["_here_forget"] = workspace_id
    st.session_state["_here_saved"] = False


def forget_in_browser() -> None:
    workspace_id = st.session_state.get("_here_forget")
    if workspace_id and here.available:
        news = here.ask_browser("forget", workspace_id)
        if news.get("kind") == "gone":
            st.session_state.pop("_here_forget")
            if news.get("left"):  # another workspace of this browser
                st.session_state["_here_saved"] = True
                st.rerun()


@dialog("Delete my data?")
def _delete_here_dialog() -> None:
    def delete() -> None:
        visit = current_visit()
        if visit.here and visit.role == OWNER:
            storage.delete_workspace(visit.space.id)
            _forget_here(visit.space.id)
            st.session_state["_gate_note"] = "Your documents and chats were deleted."
            leave()

    confirm("This deletes all documents and chats of this workspace from your browser. They are "
            "saved nowhere else, so you can't undo it.", "Delete my data", delete)


def render_delete_here(place: str) -> None:
    if st.button("Delete my data", icon=":material/delete:", key=f"delete_here_{place}",
                 type="tertiary" if place == "files" else "secondary",
                 width="content" if place == "files" else "stretch"):
        _delete_here_dialog()


def _account_tabs() -> User | None:
    """A new account, already saved, or one that signed in."""
    problem = storage.sign_up_problem()
    if problem:
        st.write(problem)
        return _sign_in_form()
    new, existing = st.tabs(["I'm new here", "I have an account"])
    with new:
        user = _new_account_form("viewer", "Create account")
        st.caption(f"Free: {_allowance(storage.sign_up_rules())}. Keep your password safe: "
                   "it can't be reset.")
        if user:
            try:
                storage.sign_up(user)
            except StorageError as exc:
                st.error(str(exc))
                return None
            return user
    with existing:
        return _sign_in_form()


def _allowance(rules: storage.SignUp) -> str:
    many = rules.workspaces != 1
    return (f"{rules.workspaces} workspace{'s' if many else ''} with up to "
            f"{rules.pages:,} pages{' each' if many else ''}")


def _limits_of(user: User | None) -> storage.SignUp | None:
    """The limits for accounts that nobody gave the right to create workspaces."""
    return None if user is None or may_create(user) else storage.sign_up_rules()


def _no_right_to_create(user: User) -> str | None:
    """Why this account can't create a workspace, or None."""
    rules = _limits_of(user)
    if rules is None:
        return None
    if not rules.on:
        return "Your account can't create workspaces. Ask an admin."
    if storage.owned(user.username) >= rules.workspaces:
        return f"Your account can have {_allowance(rules)}."
    return None


def _open_with_token(visit: Visit, entered: str) -> None:
    try:
        token = storage.normalize_workspace_token(entered)
    except ValueError as exc:
        st.error(str(exc))
        return
    space = storage.find_by_token(token)
    if space is None:
        st.error("No workspace has this token. Check that you copied all of it.")
        return
    if not space.token:
        storage.remember_token(space.id, token)
    if visit.user and may_create(visit.user):
        # Imported workspaces have no owner yet.
        storage.claim(space.id, visit.user.username, as_owner=visit.user.role == "admin")
    member = visit.user and storage.role_of(space.id, visit.user.username)
    if visit.accounts and not space.link_on and not member:
        st.error("This workspace is only for invited people. Ask its owner for an invitation.")
        return
    enter(space.id, token)


@dialog("New workspace")
def _create_dialog() -> None:
    with st.form("create_form", border=False):
        name = st.text_input("Name", placeholder="For example: Sales team", max_chars=60)
        st.caption(f"Chats and documents clear {storage.span(storage.DEFAULT_DAYS)} after they were last "
                   "used. You can change that in Settings.")
        submitted = st.form_submit_button("Create workspace", type="primary", width="stretch")
    if not submitted:
        return
    visit = current_visit()
    problem = visit.accounts and (
        _no_right_to_create(visit.user) if visit.user else "Sign in again first.")
    if problem:
        st.error(problem)
        return
    try:
        workspace_id, token = storage.create_workspace(name, visit.key, _limits_of(visit.user))
    except StorageError as exc:
        st.error(str(exc))
        return
    if not visit.accounts:
        st.session_state["_new_token"] = True
    enter(workspace_id, token)


def _render_opening() -> None:
    """While the browser sends the copy it has."""
    attempt = st.session_state.setdefault("_opening", secrets.token_hex(4))
    news = here.ask_browser("open", version=attempt)
    kind = news.get("kind")
    if not kind:
        st.write("Opening your documents from this browser ...")
    else:
        st.session_state.pop("_opening")
        opened = here.redeem(str(news.get("ticket"))) if kind == "open" else None
        st.session_state.pop("_open_here", None)
        if opened:
            st.session_state["_here_saved"] = True
            enter(*opened)
        st.query_params.clear()
        if kind == "none":
            st.session_state["_here_saved"] = False
            st.session_state["_gate_note"] = "This browser no longer has your documents."
        else:
            st.session_state["_gate_note"] = str(news.get("text") or "")[:200] or (
                "Your documents couldn't be opened. Try again.")
        st.rerun()
    if st.button("Go to the start page", width="stretch"):
        st.session_state.pop("_open_here", None)
        st.session_state.pop("_opening", None)
        st.query_params.clear()
        st.rerun()


def _start_here() -> None:
    try:
        workspace_id, token = storage.start_here()
    except StorageError as exc:
        st.session_state.pop("_example", None)
        st.error(str(exc))
    else:
        enter(workspace_id, token)


def _render_start_here() -> None:
    """The way in for everyone without an account."""
    if here.saved():
        if st.button("Continue with your documents", icon=":material/folder_open:",
                     type="primary", width="stretch"):
            st.session_state["_open_here"] = True
            st.rerun()
        st.caption("They are saved in this browser.")
        return
    if here.ask_browser("look").get("kind") == "found":
        st.session_state["_here_saved"] = True
        st.rerun()
    if st.button("Start without an account", icon=":material/upload_file:", type="primary",
                 width="stretch"):
        _start_here()
    if st.button("Try an example", icon=":material/lightbulb:", width="stretch"):
        st.session_state["_example"] = True  # app.py adds the document
        _start_here()
    st.caption("Your documents are saved only in this browser. The server reads them to answer "
               "you, but doesn't save them.")


def render_gate(visit: Visit) -> None:
    """The first page: open or create a workspace."""
    trying = here.offered() and visit.accounts and not visit.user
    with st.container(key="gate"):
        form, picture = st.columns(2)
        with picture:
            render_proof()
        left = form.container(key="gate_form")
    with left:
        render_brand()
        render_welcome(
            "Ask your documents" if trying else "Open your workspace",
            ("Add files, ask questions" if trying else "Ask questions about your documents")
            + " and get answers with page references."
            + ("" if visit.user else " No account needed."),
        )
        if st.session_state.get("_open_here"):
            _render_opening()
            return
        forget_in_browser()
        gone = st.session_state.pop("_gate_note", None)
        if gone:
            st.warning(gone)
        elif visit.accounts and st.query_params.get("w"):
            # Someone copied the address of their browser instead of a guest link.
            st.info("This address only works for members of the workspace. "
                    + ("" if visit.user else "If you are one, sign in below. ")
                    + "Otherwise ask the person who sent it for a guest link.")
        mine = storage.my_workspaces(visit.user.username) if visit.user else []
        if mine:
            st.subheader("Your workspaces", anchor=False)
            with st.container(key="my_workspaces"):
                for workspace_id, name, role in mine:
                    if st.button(f"{plain(name)} · {role}", key=f"open_space_{workspace_id}",
                                 icon=":material/folder:", width="stretch"):
                        enter(workspace_id)
        if trying or here.saved():
            _render_start_here()
        # For a new visitor, starting comes first. Who was sent here finds the rest open.
        sent = bool(gone or st.query_params.get("w") or st.session_state.get("_after_sign_in"))
        others = st.expander("Open a shared workspace or sign in", icon=":material/group:",
                             expanded=sent) if trying else st.container()
        with others:
            with st.form("token_form"):
                entered = st.text_input(
                    "Workspace token", type="password",
                    help="The 20-character token you were given. Dashes and spaces are ignored.",
                )
                submitted = st.form_submit_button(
                    "Open workspace", type="secondary" if mine or trying else "primary", width="stretch"
                )
            if submitted:
                _open_with_token(visit, entered)
            create = st.session_state.pop("_after_sign_in", "") == "create"
            no_right = _no_right_to_create(visit.user) if visit.user else None
            if not no_right and st.button(
                "Create a new workspace", icon=":material/add:", width="stretch"
            ):
                create = True
            if create and no_right:
                st.warning(no_right)
            elif create and visit.accounts and not visit.user:
                _start_dialog()
            elif create:
                _create_dialog()
            if visit.user:
                _account_row(visit)
            elif visit.accounts and st.button(
                "Sign in to see your workspaces", icon=":material/login:", width="stretch"
            ):
                sign_in_dialog("Sign in to see the workspaces you were invited to.")
        if not visit.accounts:
            st.caption("Anyone with a workspace's token can read and change its documents, "
                       "so treat it like a password.")


def _account_row(visit: Visit) -> None:
    st.caption(f"Signed in as {plain(visit.user.username)}")
    if st.button("Change password", icon=":material/key:", width="stretch"):
        _password_dialog()
    if visit.admin and st.button("Privacy", icon=":material/lock:", width="stretch"):
        _privacy_dialog()
    if visit.admin and st.button("Use today", icon=":material/monitoring:", width="stretch"):
        _use_dialog()
    if visit.admin and st.button("Storage", icon=":material/data_usage:", width="stretch"):
        _storage_dialog()
    if visit.admin and st.button("New accounts", icon=":material/group_add:", width="stretch"):
        _sign_up_dialog()
    if visit.admin and st.button("Backup", icon=":material/database:", width="stretch"):
        _backup_dialog()
    if st.button("Sign out", icon=":material/logout:", width="stretch"):
        sign_out()


@dialog("Change password")
def _password_dialog() -> None:
    visit = current_visit()
    if visit.user is None:
        st.error("Sign in again first.")
        return
    if visit.key in load_users():
        st.info("This account is kept in the server's settings. "
                "Change its password there with `online_account.py`.")
        return
    with st.form("password_form", border=False):
        old = st.text_input("Current password", type="password", autocomplete="current-password")
        new = st.text_input("New password", type="password", autocomplete="new-password",
                            help="At least 12 characters.")
        again = st.text_input("New password again", type="password", autocomplete="new-password")
        submitted = st.form_submit_button("Change password", type="primary", width="stretch")
    if not submitted:
        return
    if new != again or password_problem(new):
        st.error(password_problem(new) or "The two new passwords are different.")
        return
    if _check_password(visit.user.username, old):
        user = User(visit.user.username, hash_password(new), visit.user.role)
        storage.save_account(user, new=False)
        remember_user(user)
        notify("Password changed. Other windows were signed out.")
        st.rerun()


def warn_admin(visit: Visit) -> None:
    if visit.admin:
        warning = storage.usage().warning
        if warning:
            st.warning(warning, icon=":material/data_usage:")


def _megabytes(size: float) -> str:
    return f"{size / 1e9:,.1f} GB" if size >= 1e9 else f"{size / 1e6:,.0f} MB"


@dialog("Privacy")
def _privacy_dialog() -> None:
    if not current_visit().admin:
        st.error("Only an admin can do this.")
        return
    policy = privacy.load_policy(True)
    private = st.toggle("Private mode", value=policy.private)
    st.caption("Questions and passages go only to providers that promise not to train on them. "
               "Everyone uses the providers you approve here.")
    approved = st.multiselect(
        "Approved providers", list(privacy.PROMISES), default=policy.approved, disabled=not private,
        help="Providers without a clear promise, such as Gemini's free plan, can't be approved.",
    )
    new_keys: dict[str, str] = {}
    for name in approved if private else []:
        promise = privacy.PROMISES[name]
        st.markdown(f"**{name}**")
        st.caption(f"{promise.note} [More]({promise.link})")
        if PROVIDERS[name]["local"]:
            continue
        saved = privacy.team_key(name)
        typed = st.text_input(
            f"Team key for {name}", type="password", key=f"team_key_{name}",
            placeholder=f"Saved, ends in {saved[-4:]}" if saved else "Optional",
            help="Everyone then uses this key and nobody needs their own. It is kept encrypted "
            "and never shown again.",
        ).strip()
        if typed:
            new_keys[name] = typed
        elif saved and st.checkbox(f"Remove the saved key for {name}"):
            new_keys[name] = ""
    daily = st.number_input(
        "Questions a day for each person", 1, 10_000, policy.daily,
        help="With a team key. All guests of a workspace together count as one person.",
    )
    hide = st.toggle("Hide personal details", value=policy.hide)
    st.caption("Phone numbers, email addresses, Aadhaar, PAN, bank accounts and cards are "
               "replaced before anything is sent, and put back in the answer. Names, addresses "
               "and other details are not hidden.")
    if not st.button("Save", type="primary", width="stretch"):
        return
    if private and not approved:
        st.error("Approve at least one provider, or nobody gets answers.")
        return
    for name, key in new_keys.items():
        if key:
            preset = PROVIDERS[name]
            with st.spinner(f"Checking the key for {name} ..."):
                report = check_connection(
                    name, key, preset["base_url"], preset["model"], deny_training=STRICT)
            if not report["ok"]:
                st.error(f"The key for {name} was not saved: {report['message']}")
                return
    for name, key in new_keys.items():
        privacy.save_team_key(name, key)
    privacy.save_policy(privacy.Policy(private, approved, hide, int(daily)))
    notify("Privacy settings saved.")
    st.rerun()


@dialog("Use today")
def _use_dialog() -> None:
    if not current_visit().admin:
        st.error("Only an admin can do this.")
        return
    spent, policy = storage.spent_today(), privacy.load_policy(True)
    reused = spent.pop(("", storage.REUSED), (0, 0))[0]
    providers = [name for name in privacy.PROMISES
                 if privacy.team_key(name) or any(used == name for used, _model in spent)]
    if not providers:
        st.caption("Nobody has used a team key. Save one under Privacy to give everyone answers.")
        return
    for name in providers:
        st.subheader(name, anchor=False)
        free = PROVIDERS[name].get("free_day")
        models = dict.fromkeys([*(privacy.models(name) if free else []),
                                *(model for used, model in spent if used == name)])
        if not models:
            st.caption("Not used today.")
        for model in models:
            requests, tokens = spent.get((name, model), (0, 0))
            title = f"**{plain(model.split('/')[-1])}**"
            if not free:
                st.markdown(f"{title}: {requests:,} requests, about {tokens:,} tokens")
                continue
            share = max(requests / free[0], tokens / free[1])
            st.progress(min(1.0, share), f"{title}: {requests:,} of {free[0]:,} requests, about "
                                         f"{tokens:,} of {free[1]:,} tokens")
        if free:
            st.caption(f"These are {name}'s limits for the free plan. When one model is used up, "
                       "the app goes on with the next.")
    if reused:
        st.caption(f"{reused:,} answer{'' if reused == 1 else 's'} came from saved ones "
                   "and used nothing.")

    people = storage.questions_by_person()
    if people:
        st.subheader("Questions", anchor=False)
        names = {key: user.username for key, user in all_accounts().items()}
        for who, count in people[:20]:
            shown = names.get(who) or (
                "People without an account" if who == TRYING
                else "Guests of a workspace" if who.startswith("guests of ")
                else "A removed account")
            most = storage.sign_up_rules().questions if who == TRYING else policy.daily
            st.html(f'<div class="event"><span>{html.escape(shown)}</span>'
                    f'<time>{count:,} of {most:,}</time></div>')
    st.caption(f"Counted since {when(storage.day_started(), '%H:%M')} by this app. The provider's own count can differ, "
               "for example when the same key is used elsewhere.")


@dialog("Storage")
def _storage_dialog() -> None:
    visit = current_visit()
    if not visit.admin:
        st.error("Only an admin can do this.")
        return
    use = storage.usage()
    st.progress(use.share, f"Documents and chats: {_megabytes(use.used)} of "
                           f"{_megabytes(use.capacity)} ({use.share:.0%})")
    if use.memory:
        st.progress(use.memory_share, f"Memory: {_megabytes(use.memory[0])} of "
                                      f"{_megabytes(use.memory[1])} ({use.memory_share:.0%})")
    st.caption("Two thirds of the disk stay free, so that a backup can always be restored.")

    st.subheader("Largest workspaces", anchor=False)
    names = {workspace_id: name for workspace_id, name, _role in
             storage.my_workspaces(visit.user.username)}
    people = {key: user.username for key, user in all_accounts().items()}

    def label(size: storage.Size) -> str:
        # Other people's workspace names are their own business.
        name = names.get(size.workspace)
        owner = people.get(size.owner, size.owner)
        return name or (f"Workspace of {owner}" if owner else f"No owner ({size.workspace[:6]})")

    sizes = [size for size in storage.largest_workspaces() if size.pages]
    for size in sizes:
        st.progress(min(1.0, size.pages / max(1, size.limit)),
                    f"{plain(label(size))}: {size.pages:,} of {size.limit:,} pages")
    if not sizes:
        st.caption("No documents yet.")

    st.subheader("Limits", anchor=False)
    st.caption("A page is about 350 words of text.")
    usual = st.number_input("Pages for each workspace", 100, 1_000_000,
                            storage.default_page_limit(), step=500)
    chosen = own = None
    if sizes and st.toggle("Give one workspace a different limit"):
        chosen = st.selectbox("Workspace", sizes, format_func=label)
        own = st.number_input("Its pages", 100, 1_000_000, chosen.limit, step=500,
                              key=f"own_{chosen.workspace}")
    if st.button("Save limits", type="primary", width="stretch"):
        storage.set_default_page_limit(usual)
        if chosen:
            storage.set_page_limit(chosen.workspace, None if own == usual else own)
        notify("Limits saved.")
        st.rerun()


@dialog("New accounts")
def _sign_up_dialog() -> None:
    if not current_visit().admin:
        st.error("Only an admin can do this.")
        return
    rules = storage.sign_up_rules()
    on = st.toggle("People can create their own account", value=rules.on)
    st.caption("They need one only for a workspace of their own. When this is off, people need an "
               "invitation. Guest links work without an account either way.")
    workspaces = st.number_input("Workspaces for each new account", 1, 100, rules.workspaces,
                                 disabled=not on)
    pages = st.number_input("Pages for each of these workspaces", 50, 1_000_000, rules.pages,
                            step=50, disabled=not on,
                            help="For workspaces made from now on. Under Storage you can change "
                            "the limit of one workspace.")
    trying = st.toggle("People can start without an account", value=rules.trying)
    st.caption("Their documents are saved only in their own browser. The server keeps them in "
               "memory while they use the app, as many as fit.")
    questions = st.number_input(
        "Questions a day for all of them together", 0, 10_000, rules.questions, step=10,
        disabled=not trying, help="With a team key. With their own key or Private AI there is "
        "no limit.")
    st.caption(f"{storage.new_accounts()} new in the last 24 hours. No more than "
               f"{storage.SIGN_UPS_A_DAY} a day, and none while the server is "
               f"{storage.WARN_AT:.0%} full.")
    if st.button("Save", type="primary", width="stretch"):
        storage.save_sign_up_rules(storage.SignUp(
            on, int(workspaces), int(pages), trying, int(questions)))
        notify("Settings for new accounts saved.")
        st.rerun()


@dialog("Backup")
def _backup_dialog() -> None:
    if not current_visit().admin:
        st.error("Only an admin can do this.")
        return
    st.write("A backup holds every workspace, account and chat in one encrypted file.")
    if st.button("Make a backup", icon=":material/database:", type="primary", width="stretch"):
        st.session_state["_backup"] = storage.backup()
    data = st.session_state.get("_backup")
    if data:
        st.download_button(
            f"Download ({max(len(data) / 1e6, 0.1):.1f} MB)", data,
            file_name=f"docuask-{when(time.time(), '%Y-%m-%d')}.db", icon=":material/download:",
            mime="application/octet-stream", width="stretch", on_click="ignore",
        )
    st.caption("Keep the app's DATA_KEY as well, in another place: without it nobody can open "
               "the backup. A backup still holds what clears later, so delete old ones.")

    if st.toggle("Restore a backup"):
        chosen = st.file_uploader("Backup file", type=["db"])
        st.warning("This replaces every workspace, account and chat with the ones in the backup. "
                   f"What is here now is kept for {storage.REPLACED_DAYS} days on the server.")
        sure = st.checkbox("Yes, replace everything")
        if st.button("Restore", width="stretch", disabled=not (chosen and sure)):
            try:
                count = storage.restore(chosen.getvalue())
            except StorageError as exc:
                st.error(str(exc))
            else:
                notify(f"Restored {count} workspace{'' if count == 1 else 's'}.")
                leave()

    old = storage.old_copies()
    if old and st.toggle("Delete old copies without encryption"):
        size = sum(path.stat().st_size for path in old) / 1e6
        st.write(f"{len(old)} file{'' if len(old) == 1 else 's'} from before the database, "
                 f"{size:.1f} MB. Their documents and chats were moved to the database, "
                 "but anyone who can read the server's files can read these.")
        checked = st.checkbox("I opened my workspaces and everything is there")
        st.caption("You can't undo this.")
        if st.button("Delete old copies", width="stretch", disabled=not checked):
            count = storage.delete_old_copies()
            notify(f"Deleted {count} old file{'' if count == 1 else 's'}.")
            st.rerun()


def render_invitation(visit: Visit, code: str) -> None:
    """The page an invitation link opens."""
    def join(new_account: User | None = None) -> None:
        user = new_account or current_visit().user
        try:
            workspace_id = storage.accept_invite(code, user.username, new_account)
        except StorageError as exc:
            st.error(str(exc))
            return
        if new_account:
            remember_user(all_accounts()[user_key(user.username)])
        enter(workspace_id)

    with st.container(key="gate"):
        form, picture = st.columns(2)
        with picture:
            render_proof()
        left = form.container(key="gate_form")
    with left:
        render_brand()
        invite = storage.find_invite(code)
        if invite is None:
            render_welcome("This invitation doesn't work any more",
                           "It was used, cancelled, or is older than "
                           f"{storage.INVITE_DAYS} days. Ask for a new one.")
        else:
            may = {OWNER: "manage everything", EDITOR: "add and delete documents and ask questions",
                   VIEWER: "read and ask questions"}[invite.role]
            render_welcome(f"Join {invite.name}",
                           f"{invite.by or 'Someone'} invited you as {invite.role}. You can {may}.")
            if visit.user:
                st.caption(f"Signed in as {plain(visit.user.username)}")
                if st.button("Join workspace", type="primary", width="stretch"):
                    join()
            else:
                new, existing = st.tabs(["I'm new here", "I have an account"])
                with new:
                    account = _new_account_form("viewer", "Create account and join")
                    if account:
                        join(account)
                with existing:
                    user = _sign_in_form()
                    if user:
                        remember_user(user)
                        join()
        if st.button("Go to the start page", width="stretch"):
            st.query_params.clear()
            st.rerun()


# ---------------------------------------------------------------------------
# Sharing
# ---------------------------------------------------------------------------

def _app_address() -> str:
    try:
        parts = urlsplit(st.context.url or "")
    except Exception:
        return ""
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}" if parts.netloc else ""


@dialog("Share", width="medium")
def share_dialog() -> None:
    visit = allowed("edit")
    if visit is None or visit.here:
        return
    if not visit.accounts:
        _start_sharing(visit)
        return
    owner = can(visit.role, "manage")
    _render_link(visit, owner)
    if owner:
        st.divider()
        _render_invites(visit)
    st.divider()
    _render_people(visit, owner)


def _start_sharing(visit: Visit) -> None:
    st.write("To invite people as viewers or editors, first make an account for yourself. "
             "You become the owner of this workspace.")
    st.caption("From then on, people who only have the token or guest link can read and ask, "
               "and you sign in to change anything. This applies to every workspace here.")
    user = _new_account_form("admin", "Create my account")
    if user and not all_accounts():  # nobody was faster
        storage.save_account(user, new=True)
        storage.claim(visit.space.id, user.username, as_owner=True)
        remember_user(user)
        notify("Your account is ready. Open Share again to invite people.")
        st.rerun()


def _render_people(visit: Visit, owner: bool) -> None:
    st.subheader("People", anchor=False)
    names = {key: user.username for key, user in all_accounts().items()}
    remove = "Remove"
    for account, role in storage.members(visit.space.id):
        label = names.get(account, account) + (" (you)" if account == visit.key else "")
        if not owner:
            st.write(f"{plain(label)} · {role}")
            continue
        options = [OWNER, EDITOR, VIEWER, remove]
        chosen = st.selectbox(
            plain(label), options, index=options.index(role), key=f"member_{account}_{role}",
            format_func=str.capitalize,
        )
        if chosen != role:
            try:
                storage.set_member(
                    visit.space.id, account, None if chosen == remove else chosen, visit.name
                )
            except StorageError as exc:
                st.error(str(exc))
            else:
                if chosen == remove and visit.space.link_on:
                    st.session_state["_removed"] = names.get(account, account)
                st.rerun(scope="fragment")
    removed = st.session_state.pop("_removed", None)
    if removed:
        st.warning(f"{plain(removed)} was removed, but can still read this workspace if they have "
                   "the guest link. Make a new link above to stop that.")


def _render_invites(visit: Visit) -> None:
    st.subheader("Invite members", anchor=False)
    st.caption("For people who add documents or manage the workspace. They need an account, "
               "which they create with the link.")
    left, right = st.columns(2)
    role = left.selectbox("They can be", [VIEWER, EDITOR, OWNER], format_func=str.capitalize,
                          help="Viewer: read and ask. Editor: also add and delete documents. "
                               "Owner: also manage people and settings.")
    uses = right.selectbox("Link works for", [1, 10, 50],
                           format_func=lambda n: "1 person" if n == 1 else f"{n} people")
    if st.button("Create invitation link", icon=":material/link:", type="primary",
                 width="stretch"):
        code = storage.create_invite(visit.space.id, role, visit.name, uses)
        show_copyable(f"{_app_address()}/?invite={code}", "link")
        st.caption(f"Copy it now: it's shown only once. It works for {storage.INVITE_DAYS} days.")
    for invite in storage.invites(visit.space.id):
        left, right = st.columns([3, 1], vertical_alignment="center")
        left.caption(f"{invite.role.capitalize()} link · {invite.uses_left} left · "
                     f"until {day(invite.expires)}")
        if right.button("Cancel", key=f"cancel_{invite.id}", width="stretch",
                        help="The link stops working."):
            storage.cancel_invite(visit.space.id, invite.id, visit.name)
            st.rerun(scope="fragment")


def _render_link(visit: Visit, owner: bool) -> None:
    st.subheader("Guest link", anchor=False)
    space = visit.space
    if owner:
        on = st.toggle("Anyone with the link can read and ask questions", value=space.link_on,
                       key=f"link_{space.link_on}")
        if on != space.link_on:
            storage.set_link(space.id, on, visit.name)
            st.rerun(scope="fragment")
    if not space.link_on:
        st.caption("Off: only the people above can open this workspace.")
        return
    if space.token:
        show_copyable(f"{_app_address()}/?guest={space.token}", "guest link")
        st.caption("No account needed. Guests see all documents and chats here, "
                   "but can't change them.")
        with st.expander("Use a token instead"):
            show_copyable(format_token(space.token), "token")
            st.caption("It does the same as the link. People enter it on the start page.")
    if owner and st.button("Make a new link", icon=":material/autorenew:", width="stretch",
                           help="The old link and token stop working for everyone."):
        token = storage.replace_token(space.id, visit.name)
        if st.session_state.get("workspace_token"):
            st.session_state["workspace_token"] = token
        st.rerun(scope="fragment")


# ---------------------------------------------------------------------------
# Settings and history
# ---------------------------------------------------------------------------

NEVER = 0  # in the menus; None would mean "nothing chosen"
_DAYS = [storage.DEFAULT_DAYS, 7, 30, 90, NEVER]


def _days_label(days: float) -> str:
    if days == NEVER:
        return "Never"
    return f"After {storage.span(days)}"


def clearing_note(space: Workspace) -> str:
    """One line for everyone about when documents go."""
    if space.here:
        try:
            browser = st.context.headers.get("User-Agent") or ""
        except Exception:
            browser = ""
        safari = "Safari/" in browser and not re.search("Chrom|CriOS|Edg|FxiOS|Android", browser)
        return ("Saved only in this browser. If you clear the browser's data, they are gone."
                + (" Safari can also delete them after 7 days without a visit." if safari else ""))
    if space.docs_clear_at is None:
        return ""
    moment = when(space.docs_clear_at) if space.doc_days < 3 else day(space.docs_clear_at)
    return f"Clears on {moment} if nobody uses this workspace before then."


@dialog("Workspace settings")
def settings_dialog() -> None:
    visit = allowed("manage")
    if visit is None:
        return
    space = visit.space
    name = st.text_input("Name", value=space.name, max_chars=60)

    def days(label: str, current: float | None, explanation: str) -> float | None:
        kept = current or NEVER
        options = _DAYS if kept in _DAYS else [kept, *_DAYS]
        return st.selectbox(label, options, index=options.index(kept),
                            format_func=_days_label, help=explanation) or None

    chat_days = days("Clear chats", space.chat_days, "Counted from the last message in each chat.")
    doc_days = days("Clear documents", space.doc_days,
                    "Counted from the last time anyone used this workspace.")
    st.caption("Cleared chats and documents are deleted for everyone. You can't get them back.")
    now_gone = storage.chats_to_clear(space.id, chat_days) if chat_days != space.chat_days else 0
    agreed = True
    if now_gone:
        agreed = st.checkbox(f"Yes, delete {now_gone} older chat{'' if now_gone == 1 else 's'} now")
    if st.button("Save", type="primary", width="stretch", disabled=not agreed):
        try:
            if storage.clean_name(name) != space.name:
                storage.rename_workspace(space.id, name, visit.name)
        except StorageError as exc:
            st.error(str(exc))
            return
        if (chat_days, doc_days) != (space.chat_days, space.doc_days):
            storage.set_timers(space.id, chat_days, doc_days, visit.name)
            storage.purge(every=0)
        notify("Settings saved.")
        st.rerun()

    st.divider()

    def delete() -> None:
        if allowed("manage"):
            storage.delete_workspace(space.id)
            st.session_state["_gate_note"] = "The workspace was deleted."
            leave()

    if st.toggle("Delete this workspace"):
        confirm("This deletes all its documents and chats for everyone. You can't undo it.",
                "Delete workspace", delete)


_LEVELS = {
    False: "Protected",
    True: "Secret",
}


@dialog("Protection from AI providers")
def protection_dialog() -> None:
    visit = allowed("manage")
    if visit is None:
        return
    now = privacy.load_protection(visit.space.id)
    secret = st.radio(
        "Level", list(_LEVELS), index=int(now.secret), format_func=_LEVELS.get,
        captions=[
            "Questions and the best passages go to an AI provider, with details hidden.",
            "AI is off. You get the matching passages and pages, and nothing is ever sent "
            "to an AI provider.",
        ],
    )
    typed = st.text_area(
        "Secret words, one per line", value="\n".join(now.words), height=140, disabled=secret,
        placeholder="Project Falcon\nAcme Industries",
        help="Names of clients, projects or products. The AI sees {{SECRET_1}} instead, and "
        "the answer shows the real word. Add each spelling that your documents use.",
    )
    st.caption("Only owners see this list. Words that aren't on it are sent as they are, and "
               "other details can still give away who or what is meant.")
    if now.secret and not secret:
        st.warning("From then on, questions in this workspace send passages to an AI provider.")
    if not st.button("Save", type="primary", width="stretch"):
        return
    try:
        words = now.words if secret else privacy.read_words(typed)
    except ValueError as exc:
        st.error(str(exc))
        return
    new = privacy.Protection(secret, words)
    if new != now:
        privacy.save_protection(visit.space.id, new, visit.name)
    notify("Protection saved.")
    st.rerun()


@dialog("History", width="medium")
def history_dialog() -> None:
    visit = allowed("ask")
    if visit is None or visit.role == GUEST:
        return
    rows = storage.events(visit.space.id)
    st.caption(f"The last {len(rows)} changes. Entries older than {storage.EVENT_DAYS} days "
               "are deleted.")
    with st.container(height=420, border=False):
        for at, by, text in rows:
            line = f"{by} {text}" if by else text[:1].upper() + text[1:]
            st.html(f'<div class="event"><span>{html.escape(line)}</span>'
                    f'<time>{html.escape(when(at))}</time></div>')


def render_workspace_name(visit: Visit, chat_id: str, seen: tuple) -> None:
    """The workspace's name and who is here."""
    render_brand()
    st.html(f'<div class="space-name">{html.escape(visit.space.name)}</div>')
    if visit.accounts and not visit.here:
        st.caption(f"You are {'a guest' if visit.role == GUEST else visit.role} here")
    live(visit.space.id, chat_id, seen, time.monotonic(), visit.name)


def render_share_button(visit: Visit) -> None:
    if can(visit.role, "edit") and st.button("Share", icon=":material/person_add:"):
        if visit.here:
            _keep_dialog()
        else:
            share_dialog()


def render_workspace_section(visit: Visit) -> None:
    if visit.here and st.button(
        "Save online", icon=":material/cloud_upload:", width="stretch",
        help="In an account, to share it or open it on other devices."
    ):
        _keep_dialog()
    if visit.here:
        render_delete_here("workspace")
    if visit.user is None and not visit.here:
        st.text_input("Your name", key="display_name", max_chars=30,
                      placeholder="Shown next to your questions")
    if can(visit.role, "manage") and not visit.here and st.button(
        "Settings", icon=":material/settings:", width="stretch"
    ):
        settings_dialog()
    if can(visit.role, "manage") and st.button(
        "Protection", icon=":material/shield:", width="stretch"
    ):
        protection_dialog()
    if visit.role != GUEST and st.button("History", icon=":material/history:", width="stretch"):
        history_dialog()
    if not visit.accounts and visit.space.token:
        with st.expander("Workspace token"):
            show_copyable(format_token(visit.space.token), "token")
            st.caption("Enter it on another device to open the same documents. "
                       "Share it only with people who should see them.")


@dialog("Leave this workspace?")
def _leave_dialog(token: str) -> None:
    st.write("Your documents stay saved, but you need this token to get back in. Copy it first.")
    show_copyable(format_token(token), "token")
    confirm("", "Leave workspace", leave)


def render_leaving(visit: Visit) -> None:
    label = ("All workspaces" if visit.user else "Start page" if visit.here
             else "Leave workspace")
    if st.button(label, icon=":material/meeting_room:", width="stretch"):
        if visit.role in (OWNER, EDITOR) and not visit.accounts and visit.space.token:
            _leave_dialog(visit.space.token)
        else:
            leave()
    if visit.user:
        _account_row(visit)


def render_new_token() -> None:
    """After creating a workspace without accounts: the token is the only way back."""
    if not st.session_state.get("_new_token"):
        return
    with st.container(key="new_token"):
        st.warning("Save your workspace token now. It's the only way back to these documents.")
        show_copyable(format_token(st.session_state["workspace_token"]), "token")
        if st.button("I've saved it", icon=":material/check:"):
            st.session_state.pop("_new_token")
            st.rerun()
