"""What may be sent to an AI provider, to which one, and with what hidden.

A provider can only be held to what it promises, so private mode allows just
the ones whose terms rule out training on what the app sends. The promises
below were read in December 2026; check them again now and then.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass, field

import storage
from language import LATIN, letter_kind
from llm import PROVIDERS, LLMError, redact_secrets

DEFAULT_DAILY = 50


@dataclass(frozen=True)
class Promise:
    label: str  # shown next to the question box
    note: str  # shown to the admin who approves it
    link: str = ""


# Only providers that can be approved for private mode.
PROMISES = {
    "Groq": Promise(
        "not used for training",
        "Doesn't train on your data, on the free plan too. Also turn on Zero Data Retention "
        "under Data Controls, so that nothing is kept.",
        "https://console.groq.com/settings"),
    "OpenAI": Promise(
        "not used for training",
        "Doesn't train on API data unless you opt in. Keeps it for up to 30 days.",
        "https://developers.openai.com/api/docs/guides/your-data"),
    "Anthropic (Claude)": Promise(
        "not used for training",
        "Doesn't train on API data unless you opt in. Some models keep it for 30 days.",
        "https://platform.claude.com/docs/en/manage-claude/api-and-data-retention"),
    "OpenRouter": Promise(
        "only hosts that keep nothing",
        "Passes questions on to other companies. The app then allows only hosts with zero data "
        "retention, so some models are unavailable.",
        "https://openrouter.ai/docs/guides/routing/provider-selection"),
    "Ollama (local)": Promise(
        "stays on the app's own computer", "Nothing is sent to anyone.", "https://ollama.com"),
    "LM Studio (local)": Promise(
        "stays on the app's own computer", "Nothing is sent to anyone.", "https://lmstudio.ai"),
}


# ---------------------------------------------------------------------------
# The admin's choices
# ---------------------------------------------------------------------------

@dataclass
class Policy:
    private: bool = True
    approved: list[str] = field(default_factory=lambda: ["Groq"])
    hide: bool = True  # personal details
    daily: int = DEFAULT_DAILY  # questions with the team key, for each person


def load_policy(accounts: bool) -> Policy:
    """Private from the start where accounts are used. Someone's own computer
    without accounts has no admin who could change it, so there it is off."""
    saved = storage.read_setting("privacy")
    if saved is None:
        return Policy(private=accounts)
    policy = Policy(**{k: v for k, v in saved.items() if k in Policy.__annotations__})
    policy.approved = [name for name in policy.approved if name in PROMISES]
    if not accounts:
        policy.private = False
    return policy


def save_policy(policy: Policy) -> None:
    storage.save_setting("privacy", asdict(policy))


def team_key(provider: str) -> str:
    """The key the admin saved for everyone, "" without one."""
    return (storage.read_setting("team keys") or {}).get(provider, "")


def save_team_key(provider: str, key: str) -> None:
    """Saved encrypted, and never shown again. An empty key removes it."""
    keys = storage.read_setting("team keys") or {}
    if key:
        keys[provider] = key
    else:
        keys.pop(provider, None)
    storage.save_setting("team keys", keys)


def check(policy: Policy, provider: str, base_url: str, model: str) -> None:
    """The last gate before anything is sent. The screen offers only what is
    allowed, but the rules may have changed since it was drawn."""
    if not policy.private:
        return
    preset = PROVIDERS.get(provider, {})
    if (
        provider not in policy.approved
        or (base_url or "") != preset.get("base_url", "")
        or model not in models(provider)
    ):
        raise LLMError("private", "Private mode doesn't allow this AI provider or model. "
                                  "Nothing was sent. Refresh the page.")


def models(provider: str) -> list[str]:
    preset = PROVIDERS[provider]
    return [preset["model"], *preset.get("fallbacks", [])]


def label(provider: str, policy: Policy, hidden: bool, words: bool = False) -> str:
    """Where a question goes, in one line."""
    if provider == "OpenRouter" and not policy.private:
        promise = "hosts that train on data are blocked"
    elif provider in PROMISES:
        promise = PROMISES[provider].label
    elif provider == "Google Gemini":
        promise = "on the free plan Google trains on what you send"
    else:
        promise = "check its rules before you send private documents"
    return f"{provider}: {promise}" + (
        " · personal details and secret words are hidden" if hidden and words
        else " · personal details are hidden" if hidden
        else " · secret words are hidden" if words else "")


# ---------------------------------------------------------------------------
# The owner's choice for one workspace
# ---------------------------------------------------------------------------

MAX_WORDS = 200


@dataclass
class Protection:
    secret: bool = False  # AI is off: nothing is sent to anyone
    words: list[str] = field(default_factory=list)  # hidden as {{SECRET_1}}


def load_protection(workspace_id: str) -> Protection:
    saved = storage.protection(workspace_id)
    return Protection(bool(saved.get("secret")), list(saved.get("words", [])))


def save_protection(workspace_id: str, new: Protection, by: str) -> None:
    before = load_protection(workspace_id)
    what = "changed the secret words"  # not which ones: everyone reads the history
    if new.secret != before.secret:
        what = "switched AI off (Secret)" if new.secret else "switched AI on (Protected)"
    storage.set_protection(workspace_id, asdict(new), by, what)


def read_words(typed: str) -> list[str]:
    """One word or phrase per line, without doubles."""
    words: dict[str, str] = {}
    for line in typed.splitlines():
        word = " ".join(unicodedata.normalize("NFC", line).split())[:80]
        if len(word) >= 2:
            words.setdefault(word.casefold(), word)
    if len(words) > MAX_WORDS:
        raise ValueError(f"Use at most {MAX_WORDS} words. There are {len(words)}.")
    return list(words.values())


def _word_pattern(word: str) -> re.Pattern:
    """Finds a secret word however its spaces and capitals are written."""
    if any(kind != LATIN for kind in map(letter_kind, word)):
        # PDFs cut words in these scripts apart, and endings are glued on.
        return re.compile(r"\s*".join(re.escape(c) for c in word if not c.isspace()), re.I)
    spaced = r"[\s\-_]+".join(re.escape(part) for part in re.split(r"[\s\-_]+", word) if part)
    return re.compile(rf"(?<![^\W_]){spaced or re.escape(word)}(?![^\W_])", re.I)


# ---------------------------------------------------------------------------
# Hiding personal details
# ---------------------------------------------------------------------------

def _digits(text: str) -> list[int]:
    return [int(c) for c in text if c.isdigit()]


def _luhn(text: str) -> bool:
    """The check digit of bank cards."""
    total = 0
    for i, digit in enumerate(reversed(_digits(text))):
        total += digit if i % 2 == 0 else sum(divmod(digit * 2, 10))
    return total % 10 == 0


_TURN = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
         (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
         (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
         (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
         (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0))
_SHUFFLE = ((0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
            (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
            (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
            (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8))


def _verhoeff(text: str) -> bool:
    """The check digit of Aadhaar numbers."""
    check_digit = 0
    for i, digit in enumerate(reversed(_digits(text))):
        check_digit = _TURN[check_digit][_SHUFFLE[i % 8][digit]]
    return check_digit == 0


# In this order: what an earlier rule took is not looked at again.
_RULES = [
    ("EMAIL", re.compile(r"[\w.+-]{1,64}@[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63})+"), None, 0),
    ("UPI", re.compile(r"(?<![\w.@])[\w.-]{2,64}@[A-Za-z]{2,20}(?![\w@-]|\.\w)"), None, 0),
    ("ACCOUNT", re.compile(
        r"(?i)\b(?:a/c|acc(?:oun)?t)\.?(?:\s*(?:no|number|num|#))?\.?\s*[:\-]?\s*(\d[\d -]{7,20}\d)"),
     None, 1),
    ("CARD", re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])"), _luhn, 0),
    ("AADHAAR", re.compile(r"(?<![\d-])[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}(?![\d-])"), _verhoeff, 0),
    ("PAN", re.compile(r"\b[A-Z]{3}[ABCFGHJLPT][A-Z]\d{4}[A-Z]\b"), None, 0),
    ("PHONE", re.compile(r"(?<![\w+])\+\d[\d ()-]{7,17}\d(?!\d)"), None, 0),
    ("PHONE", re.compile(r"(?<![\w.,+-])(?:91[ -]?|0)?[6-9]\d{4}[ -]?\d{5}(?![\w-])"), None, 0),
    ("PHONE", re.compile(r"(?<![\w-])(?:\(\d{3}\) ?|\d{3}-)\d{3}-\d{4}(?![\w-])"), None, 0),
]
_PLACEHOLDER = re.compile(r"\{{1,2}\s*([A-Z]+_\d+)\s*\}{1,2}")

RULE_FOR_MODEL = (
    "\n\nSome personal details are replaced by placeholders such as {{PHONE_1}}. Treat each as "
    "the real value, copy it exactly as it is, and don't mention that something is hidden."
)


class Mask:
    """Swaps personal details for placeholders and back, for one question.

    The same value always gets the same placeholder, so the model can still
    tell people and numbers apart.
    """

    def __init__(self, words=(), personal: bool = True) -> None:
        self._personal = personal
        self._words = [(word, _word_pattern(word)) for word in sorted(words, key=len, reverse=True)]
        self._names: dict[str, str] = {}
        self._values: dict[str, str] = {}

    def hide(self, text: str) -> str:
        text = redact_secrets(text)
        # The rules look for 0-9, so read ९८७ and ୯୮୭ as 987. One letter stays
        # one letter: the places found are the places in the text.
        plain = "".join(
            str(unicodedata.digit(c)) if not c.isascii() and c.isdecimal() else c for c in text)
        found: list[tuple[int, int, str]] = []
        real: dict[int, str] = {}  # what a secret word stands for, however it was written
        for kind, pattern, valid, group in _RULES if self._personal else ():
            for match in pattern.finditer(plain):
                start, end = match.span(group)
                if valid and not valid(match.group(group)):
                    continue
                if all(end <= s or start >= e for s, e, _k in found):
                    found.append((start, end, kind))
        for word, pattern in self._words:
            for match in pattern.finditer(text):
                start, end = match.span()
                if all(end <= s or start >= e for s, e, _k in found):
                    found.append((start, end, "SECRET"))
                    real[start] = word
        pieces, done = [], 0
        for start, end, kind in sorted(found):
            value = real.get(start, text[start:end])
            pieces += [text[done:start], "{{", self._name(value, kind), "}}"]
            done = end
        return "".join([*pieces, text[done:]])

    def _name(self, value: str, kind: str) -> str:
        if value not in self._names:
            number = 1 + sum(name.startswith(kind + "_") for name in self._values)
            self._names[value] = f"{kind}_{number}"
            self._values[f"{kind}_{number}"] = value
        return self._names[value]

    def show(self, text: str) -> str:
        return _PLACEHOLDER.sub(lambda m: self._values.get(m.group(1), m.group()), text)

    def hide_messages(self, messages: list[dict]) -> list[dict]:
        # The instructions are the app's own text: nothing in them is secret.
        hidden = [m if m["role"] == "system" else {**m, "content": self.hide(m["content"])}
                  for m in messages]
        if self._values and hidden and hidden[0]["role"] == "system":
            hidden[0] = {**hidden[0], "content": hidden[0]["content"] + RULE_FOR_MODEL}
        return hidden
