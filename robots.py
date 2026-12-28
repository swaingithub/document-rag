"""What a site allows apps to read: robots.txt as RFC 9309 describes it.

Python's own reader is not used. It asks for the file under a name many sites
refuse, takes that refusal for "everything is forbidden", and follows the first
rule that fits instead of the most exact one.
"""

from __future__ import annotations

import time
import urllib.error
from urllib.parse import unquote, urlparse

NAME = "documentqa"  # how a site can address this app
KEEP_SECONDS = 3600.0
MAX_CHARS = 500_000

Rules = list[tuple[bool, str]]  # (allowed, pattern)
_kept: dict[str, tuple[float, Rules]] = {}


def read_rules(text: str) -> Rules:
    """The rules for this app, or else those for everyone."""
    groups: dict[str, Rules] = {}
    names: list[str] = []
    in_rules = False
    for line in text[:MAX_CHARS].splitlines():
        field, colon, value = line.split("#", 1)[0].partition(":")
        field, value = field.strip().lower(), value.strip()
        if not colon:
            continue
        if field == "user-agent":
            if in_rules:
                names, in_rules = [], False
            names.append(value.lower())
            groups.setdefault(value.lower(), [])
        elif field in ("allow", "disallow"):
            in_rules = True
            if value:  # an empty "Disallow:" forbids nothing
                for name in names:
                    groups[name].append((field == "allow", unquote(value)))
    return groups.get(NAME, groups.get("*", []))


def _fits(pattern: str, path: str) -> bool:
    """``*`` stands for anything, ``$`` for the end. No regular expression: a
    site could write one that takes forever."""
    to_end = pattern.endswith("$")
    first, *rest = pattern.removesuffix("$").split("*")
    if not path.startswith(first):
        return False
    at = len(first)
    for number, part in enumerate(rest, start=1):
        if to_end and number == len(rest):
            return path.endswith(part) and len(path) - len(part) >= at
        at = path.find(part, at)
        if at < 0:
            return False
        at += len(part)
    return not to_end or at == len(path)


def fits_rules(rules: Rules, url: str) -> bool:
    """The most exact rule decides; between equals, the one that allows."""
    parsed = urlparse(url)
    path = unquote(parsed.path or "/") + (f"?{parsed.query}" if parsed.query else "")
    fitting = [(len(pattern), allowed) for allowed, pattern in rules if _fits(pattern, path)]
    return max(fitting)[1] if fitting else True


def allowed(url: str, fetch) -> bool:
    """``fetch(url)`` returns the bytes, asked for under the app's own name."""
    parsed = urlparse(url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    moment, rules = _kept.get(origin, (0.0, []))
    if not moment or time.monotonic() - moment > KEEP_SECONDS:
        try:
            rules = read_rules(fetch(f"{origin}/robots.txt").decode("utf-8", errors="replace"))
        except urllib.error.HTTPError as exc:
            if exc.code >= 500:
                return False  # the rules exist but can't be read now
            rules = []  # no rules; a site that refuses apps refuses the page too
        except Exception:
            return True  # the page itself will say what is wrong
        _kept[origin] = (time.monotonic(), rules)
    return fits_rules(rules, url)
