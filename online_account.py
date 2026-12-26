"""Add a person to the online app, or change their password or role.

    .venv/bin/python online_account.py

Asks for the account in the terminal and saves it in the APP_USERS setting on
Railway, next to the accounts already there. The password itself is never sent
or shown, only its hash. Needs ``railway login`` once, and the app's place on
Railway in ``railway-target.json`` (kept out of git):

    {"project": "<project id>", "environment": "production", "service": "<name>"}
"""

import json
import subprocess
from pathlib import Path

import auth

TARGET_PATH = Path(__file__).parent / "railway-target.json"


def target() -> list[str]:
    try:
        saved = json.loads(TARGET_PATH.read_text())
        return [part for key in ("project", "environment", "service")
                for part in (f"--{key}", saved[key])]
    except (OSError, ValueError, KeyError, TypeError):
        raise SystemExit(f"{TARGET_PATH.name} is missing or incomplete. Nothing changed.")


def railway(*args: str, stdin: str | None = None) -> str:
    where = target()
    try:
        done = subprocess.run(
            ["railway", *args, *where, "--json"],
            input=stdin, capture_output=True, text=True, timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise SystemExit(f"Railway could not be reached ({type(exc).__name__}). Nothing changed.")
    if done.returncode:
        # Its output may repeat the setting, so it isn't shown.
        raise SystemExit("Railway refused. Run `railway login`, then try again. Nothing changed.")
    return done.stdout


def main() -> None:
    # Read first: without the current accounts, saving would delete them.
    try:
        current = json.loads(railway("variable", "list")).get("APP_USERS", "")
    except (ValueError, AttributeError):
        raise SystemExit("Railway's answer could not be read. Nothing changed.")
    line = auth.ask_account()
    name, role, _hash = line.split(":", 2)
    others = [x.strip() for x in current.splitlines() if x.strip()]
    others = [x for x in others if x.partition(":")[0] != name]
    railway("variable", "set", "APP_USERS", "--stdin", stdin="\n".join([*others, line]))
    print(f"\nSaved {name} ({role}). People who can sign in: {len(others) + 1}.")
    print("The online app restarts now. Wait about a minute, then sign in.")


if __name__ == "__main__":
    main()
