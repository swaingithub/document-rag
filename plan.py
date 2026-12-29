"""What a question wants, and how to answer it.

There are no lists of words here. The app learns from the examples in
forms.json what a question for a fact, an explanation, steps, a list, a
comparison or an overview looks like, with the word table of meaning.py. So
it also understands wordings and languages that are in no example.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import threading
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import meaning
from language import words

FORMS = ("fact", "explain", "steps", "list", "compare", "overview")
EXAMPLES = Path(__file__).with_name("forms.json")
TRAINED = "question-reader.npz"  # next to the word table


@dataclass(frozen=True)
class Form:
    letters: int  # at most this much text for the AI
    floor: float  # a sentence must fit at least this well, compared to the best one
    how: str  # for online AI
    briefly: str  # for the small AI in a browser


HOW = {
    "fact": Form(4_200, 0.55, (
        "The QUESTION asks for one fact. Give it in the first sentence, in **bold**, with its unit "
        "or date. Add only the conditions and exceptions that belong to it. No headings."),
        "Reply in one to three short sentences: the fact first, then its conditions."),
    "explain": Form(6_000, 0.5, (
        "The QUESTION asks for an explanation. Begin with what it is in one or two plain sentences, "
        "and its proper name. Then build it up for someone who is new to it: the idea, how it "
        "works, why it matters, an example from the CONTEXT and its limits. Use ### headings when "
        "there are several parts."),
        "First say in one sentence what it is. Then add a short list with what the CONTEXT says "
        "about it: how it works, conditions, examples."),
    "steps": Form(5_000, 0.5, (
        "The QUESTION asks how to do something. Name the method first. Then give the steps as a "
        "numbered list in the right order, each starting with a verb, with the values and "
        "conditions of the CONTEXT. End with what to watch out for, if the CONTEXT says so."),
        "Name the method in one sentence. Then give the steps as a numbered list."),
    "list": Form(5_000, 0.5, (
        "The QUESTION asks for several things. Say in the first sentence how many the CONTEXT "
        "gives. Then list all of them, each with its **name** and a short explanation. Use a table "
        "when they share details such as amounts or dates."),
        "List all of them, one on each line, each with a few words from the CONTEXT."),
    "compare": Form(6_000, 0.5, (
        "The QUESTION asks for a comparison. Give the main difference in the first sentence. Then "
        "compare them in a table, one row for each aspect the CONTEXT covers. Say what the CONTEXT "
        "leaves open. End with when to choose which, only if the CONTEXT supports it."),
        "Give the main difference in one sentence. Then one line for each thing with what the "
        "CONTEXT says about it."),
    "overview": Form(6_000, 0.0, (
        "The QUESTION is about the source as a whole. The CONTEXT lists its parts in order. Answer "
        "exactly what is asked: a number, the list of parts, or a summary. Take numbers from the "
        "line \"Parts:\"; don't count yourself. In a summary, group what belongs together under "
        "### headings and put the most important first. Keep names and titles as they are."),
        "The CONTEXT lists the parts of the source in order. Answer what is asked. To list "
        "parts, copy the titles of the first ten at most, in the same order, one on each line "
        "starting with \"- \"."),
}


class Reader:
    """A small model that tells the forms apart, trained on the examples in a second.

    ``python plan.py`` keeps the result, for servers that start often.
    """

    def __init__(self, table: meaning.Table) -> None:
        self.table = table
        kept = _kept()
        if kept:
            self.common, self.weights = kept
        else:
            self._train(table)

    def _train(self, table: meaning.Table) -> None:
        examples = json.loads(EXAMPLES.read_text())
        pairs = [(text, form) for form in FORMS for text in examples[form]]
        pick = random.Random(3)
        for form, patterns in examples["patterns"].items():
            for pattern in patterns:  # with many subjects, so that it learns the pattern
                pairs += [(re.sub(r"\{\}", lambda _m: " ".join(
                    pick.sample(examples["subjects"], pick.choice((1, 1, 2)))), pattern), form)
                    for _ in range(8)]
        lengths = np.linalg.norm(table.vectors[::50].astype(np.float32), axis=1)
        self.common = float(np.percentile(lengths, 20))
        seen = self._look([text for text, _form in pairs])
        wanted = np.array([FORMS.index(form) for _text, form in pairs])
        weight = (1 / np.bincount(wanted))[wanted]
        weight /= weight.mean()
        target = np.eye(len(FORMS))[wanted]
        self.weights = np.zeros((seen.shape[1], len(FORMS)))
        for _ in range(600):
            error = (self._share(seen) - target) * weight[:, None]
            self.weights -= 3 * (seen.T @ error / len(seen) + 1e-4 * self.weights)

    def _look(self, texts: list[str]) -> np.ndarray:
        """The meaning of a question, of its beginning and of its end."""
        return np.concatenate([
            self.table.embed(texts),
            self.table.embed([" ".join(text.split()[:2]) for text in texts]),
            self.table.embed([" ".join(text.split()[-2:]) for text in texts]),
            np.ones((len(texts), 1), np.float32)], axis=1)

    def _share(self, seen: np.ndarray) -> np.ndarray:
        score = seen @ self.weights
        share = np.exp(score - score.max(axis=1, keepdims=True))
        return share / share.sum(axis=1, keepdims=True)

    def shares(self, texts: list[str]) -> np.ndarray:
        return self._share(self._look(texts))

    def _specific(self, word: str, whole: float, index=None) -> bool:
        """Whether a word names a subject. Common words have short vectors in the
        table, and a word that it doesn't have as a whole is a rare one."""
        parts = self.table.parts("\u2581" + word)
        whole_word = any(len(self.table.parts("\u2581" + stem)) == 1 for stem in words(word))
        if not whole_word and index is not None and all(map(index.knows, words(word))):
            return True  # rare, and in the documents
        if whole >= 0.3 or not parts or word.isdigit():
            return False
        length = np.linalg.norm(self.table.vectors[list(parts)].astype(np.float32).mean(axis=0))
        return len(parts) > 1 or float(length) > self.common

    def subjects(self, question: str, index=None) -> list[str]:
        """The words that say what a question is about, not how it is asked."""
        telling = [word for word in re.sub(r"[^\w\s\u0900-\u0dff]", " ", question).split()
                   if words(word)]
        if not telling:
            return []
        whole = self.shares(telling)[:, FORMS.index("overview")]
        return [word for word, part in zip(telling, whole) if self._specific(word, part, index)]

    def form(self, question: str, index=None) -> str:
        overview = FORMS.index("overview")
        named = self.subjects(question, index)
        share = self.shares([question])[0]
        if named:  # "What is ...?" says more about the form than a rare word does
            hidden = []
            for other in ("bread", "contract", "engine", "water"):
                text = question
                for word in named:
                    text = text.replace(word, other)
                hidden.append(text)
            share = share * np.exp(np.log(self.shares(hidden) + 1e-9).mean(axis=0) / 2)
            share = share / share.sum()
        if words(question):
            if index is not None and any(all(map(index.knows, words(word))) for word in named):
                share[overview] = 0  # "news about Delhi" is not about the whole source
            elif not named and share[overview] > 0.1:
                share[overview] = 1  # it names nothing, like "give me the gist"
        return FORMS[int(share.argmax())]


_lock = threading.Lock()
_readers: dict[int, Reader] = {}


def _mark() -> str:
    """Changes with the examples, this file and the word table."""
    table = (meaning.FOLDER / "vectors.npy").stat().st_size
    return hashlib.sha256(EXAMPLES.read_bytes() + Path(__file__).read_bytes()
                          + str(table).encode()).hexdigest()


def _kept() -> tuple[float, np.ndarray] | None:
    """What an earlier training found, if it still fits."""
    try:
        with np.load(meaning.FOLDER / TRAINED) as kept:
            return (float(kept["common"]), kept["weights"]) if kept["mark"] == _mark() else None
    except (OSError, ValueError, KeyError, zipfile.BadZipFile):
        return None


def keep() -> None:
    """Train once and keep the result next to the word table."""
    (meaning.FOLDER / TRAINED).unlink(missing_ok=True)
    trained = Reader(meaning.table())
    np.savez(meaning.FOLDER / TRAINED, common=trained.common, weights=trained.weights, mark=_mark())


def reader() -> Reader | None:
    """None without the word table: then a question is read by simple rules."""
    table = meaning.table()
    if table is None:
        return None
    with _lock:
        if id(table) not in _readers:
            _readers.clear()
            _readers[id(table)] = Reader(table)
        return _readers[id(table)]


def form_of(question: str, index=None) -> str:
    """One of FORMS, or "" when the app can't tell."""
    known = reader()
    return known.form(question, index) if known and question.strip() else ""


if __name__ == "__main__":
    keep()
    print("The question reader is ready")
