"""Search by meaning, on this server: "holidays" also finds "paid leave".

A table gives half a million words, and parts of words, of about 100 languages
192 numbers each. The meaning of a text is the average of its words. That is
less clever than an AI model, but needs no AI: a book takes a second, and the
table stays on disk, so it needs hardly any memory.

    python meaning.py        downloads the table once and makes it small

Without the table the app searches by words only.
The table comes from potion-multilingual-128M by Minish (MIT licence).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sys
import tempfile
import threading
import time
import unicodedata
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np

from language import words

FOLDER = Path(__file__).with_name("meaning")
SIZE = 192  # numbers for each word
TITLES = 0.5  # how much the title of a section counts
SOURCE = ("https://huggingface.co/minishlab/potion-multilingual-128M/resolve/"
          "73908c3438cf03b6a01bcb9611d62b23d0726f08/")
SUMS = {"model.safetensors": "14b5eb39cb4ce5666da8ad1f3dc6be4346e9b2d601c073302fa0a31bf7943397", "tokenizer.json": "19f1909063da3cfe3bd83a782381f040dccea475f4816de11116444a73e1b6a1"}
_LONGEST = 24  # letters of a word part
_SIGNS = re.compile(r"([!-/:-@\[-`{-~])")


def _key(part: str) -> int:
    return int.from_bytes(hashlib.blake2b(part.encode(), digest_size=8).digest(), "little")


class Table:
    """The words on disk: only the ones that are looked up are read."""

    def __init__(self, folder: Path) -> None:
        self.keys = np.load(folder / "keys.npy", mmap_mode="r")
        self.costs = np.load(folder / "costs.npy", mmap_mode="r")
        self.vectors = np.load(folder / "vectors.npy", mmap_mode="r")
        self.parts = lru_cache(maxsize=30_000)(self._parts)

    def _parts(self, word: str) -> tuple[int, ...]:
        """The most likely way to split a word into parts of the table (Viterbi)."""
        length = len(word)
        spans = [(start, end) for end in range(1, length + 1)
                 for start in range(max(0, end - _LONGEST), end)]
        keys = np.array([_key(word[a:b]) for a, b in spans], dtype=np.uint64)
        places = np.minimum(np.searchsorted(self.keys, keys), len(self.keys) - 1)
        known = self.keys[places] == keys
        best = [0.0] + [-1e9] * length
        back: list[tuple[int, int]] = [(0, -1)] * (length + 1)
        for (start, end), place, there in zip(spans, places.tolist(), known.tolist()):
            if there and best[start] + float(self.costs[place]) > best[end]:
                best[end], back[end] = best[start] + float(self.costs[place]), (start, place)
            if start == end - 1 and best[start] - 25 > best[end]:  # a letter it doesn't know
                best[end], back[end] = best[start] - 25, (start, -1)
        found, end = [], length
        while end:
            end, place = back[end]
            if place >= 0:
                found.append(place)
        return tuple(reversed(found))

    def embed(self, texts: list[str]) -> np.ndarray:
        """One row of length 1 for each text (0 when no word is known)."""
        result = np.zeros((len(texts), self.vectors.shape[1]), dtype=np.float32)
        for row, text in enumerate(texts):
            plain = _SIGNS.sub(r" \1 ", unicodedata.normalize("NFKC", text))
            places = [p for word in plain.split() for p in self.parts("\u2581" + word[:60])]
            if places:
                result[row] = self.vectors[places].astype(np.float32).mean(axis=0)
        return result / np.maximum(np.linalg.norm(result, axis=1, keepdims=True), 1e-9)

    def question(self, text: str) -> np.ndarray:
        """A question counts twice: as it is, and only its words that say something."""
        telling = " ".join(word for word in re.sub(r"[?,;:]", " ", text).split() if words(word))
        both = self.embed([text, telling]).sum(axis=0)
        return both / max(float(np.linalg.norm(both)), 1e-9)


@lru_cache(maxsize=1)
def table() -> Table | None:
    return Table(FOLDER) if (FOLDER / "vectors.npy").is_file() else None


class Vectors:
    """The meaning of each passage, and of its parts of a few sentences.

    A long passage is about several things, so a part can match much better.
    """

    PART = 350  # letters

    def __init__(self, texts: list[str], known: Table) -> None:
        parts: list[str] = []
        owners: list[int] = []
        for row, text in enumerate(texts):
            for part in _parts_of(text, self.PART):
                parts.append(part)
                owners.append(row)
        self.words = known
        self.owners = np.array(owners, dtype=np.int32)
        self.parts = self._small(parts)
        self.whole = self._small(texts)

    def _small(self, texts: list[str]) -> np.ndarray:
        """In one byte per number, bit by bit, so that others can go on meanwhile."""
        rows = [np.zeros((0, self.words.vectors.shape[1]), np.int8)]
        for start in range(0, len(texts), 50):
            rows.append(np.round(self.words.embed(texts[start:start + 50]) * 127).astype(np.int8))
            time.sleep(0)
        return np.concatenate(rows)

    def closeness(self, query: str, titles: list[str] | None = None) -> np.ndarray | None:
        """How far each passage stands out, in standard deviations.

        The ``titles`` of their sections count too: "Gaussian Mixture Model" is
        what a "mixture of bell curves" means, even if the passage only computes.
        """
        wanted = self.words.question(query)
        if not wanted.any() or len(self.whole) < 2:
            return None
        whole = self.whole @ wanted / 127
        best = np.full(len(whole), -1.0, dtype=np.float32)
        np.maximum.at(best, self.owners, self.parts @ wanted / 127)
        both = (whole + best) / 2
        names = sorted(set(titles or []) - {""})
        if names:
            close = dict(zip(names, (self.words.embed(names) @ wanted).tolist()))
            both += TITLES * np.array([close.get(title, 0.0) for title in titles], np.float32)
        return ((both - both.mean()) / max(float(both.std()), 1e-6)).astype(np.float32)


def warm_up() -> None:
    """Read the table once from start to end. Later its words are looked up in
    thousands of places, which takes long on a server that has just started."""
    for path in sorted(FOLDER.glob("*.npy")):
        with path.open("rb", buffering=0) as file:
            while file.read(1 << 20):
                pass


def _parts_of(text: str, size: int) -> list[str]:
    parts = [""]
    for piece in re.split(r"(?<=[.!?।])\s+|\n+", text):
        if parts[-1] and len(parts[-1]) + len(piece) > size:
            parts.append(piece)
        else:
            parts[-1] = f"{parts[-1]} {piece}".strip()
    return [part for part in parts if part] or [text]


def _start(index) -> None:
    try:
        index.meaning = Vectors([chunk.text for chunk in index.chunks], table())
    except Exception:  # the app goes on with words
        logging.getLogger("rag").exception("search by meaning")


def prepare(index) -> None:
    """Learn what the passages mean, in the background: a large workspace takes seconds."""
    if index is None or index.preparing is not None or table() is None:
        return
    index.preparing = threading.Thread(target=_start, args=(index,), daemon=True)
    index.preparing.start()


def of(index, wait: float = 2.0) -> Vectors | None:
    """What is known about the passages. A question doesn't wait long for it."""
    prepare(index)
    if index.meaning is None and index.preparing is not None:
        index.preparing.join(wait)
    return index.meaning


def _download(name: str, folder: Path) -> Path:
    path, digest = folder / name, hashlib.sha256()
    with urllib.request.urlopen(SOURCE + name, timeout=60) as answer, path.open("wb") as file:
        while data := answer.read(1 << 20):
            digest.update(data)
            file.write(data)
    if digest.hexdigest() != SUMS[name]:
        path.unlink()
        raise ValueError(f"{name} is not the expected file. Nothing was installed.")
    return path


def make(folder: Path = FOLDER, fetch=_download) -> None:
    """Make the small table: fewer numbers per word, each in one byte."""
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as work:
        vocabulary = json.loads(fetch("tokenizer.json", Path(work)).read_bytes())["model"]["vocab"]
        source = fetch("model.safetensors", Path(work))
        with source.open("rb") as file:
            start = 8 + int.from_bytes(file.read(8), "little")
        full = np.memmap(source, np.float32, "r", start).reshape(len(vocabulary), -1)
        steps = [slice(at, at + 20_000) for at in range(0, len(vocabulary), 20_000)]
        # Turned so that the first numbers say the most; the last ones can go.
        _values, axes = np.linalg.eigh(sum(np.asarray(full[s]).T @ full[s] for s in steps))
        axes = axes[:, ::-1][:, :SIZE]
        some = np.asarray(full[::max(1, len(full) // 25_000)])
        scale = 127 / np.percentile(np.abs(some @ axes), 99.9)
        keys = np.array([_key(word) for word, _cost in vocabulary], dtype=np.uint64)
        order = np.argsort(keys)
        order = order[order > 1]  # the first two mean "nothing" and "unknown"
        vectors = np.zeros((len(vocabulary), axes.shape[1]), dtype=np.int8)
        for step in steps:
            vectors[step] = np.round(np.asarray(full[step]) @ axes * scale).clip(-127, 127)
        np.save(folder / "keys.npy", keys[order])
        np.save(folder / "costs.npy",
                np.array([cost for _word, cost in vocabulary], dtype=np.float32)[order])
        np.save(Path(work) / "vectors.npy", vectors[order])
        (Path(work) / "vectors.npy").replace(folder / "vectors.npy")  # last: now it is complete
        del full


if __name__ == "__main__":
    if table() is None or "--again" in sys.argv:
        print("Downloading the table for search by meaning (530 MB, kept as 100 MB) ...")
        make()
    print("Search by meaning is ready.")
