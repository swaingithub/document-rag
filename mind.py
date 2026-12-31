"""A small AI for the search only: how well a line answers a question.

It turns a text into 384 numbers that say what it means, so "limescale" finds
"descaler" and "sheets" finds "bed linen". It is all-MiniLM-L6-v2 (Apache
Licence 2.0) with 4 bits for each weight and the 12,000 most common word parts
of English, made by tools/shrink.py of github.com/swaingithub/askable-page.

It needs only numpy. The weights stay packed in memory (8 MB): those of a layer
are unpacked when it is their turn, and thrown away after it.
"""

from __future__ import annotations

import gzip
import json
import re
import struct
import threading
import unicodedata
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path

import numpy as np

from language import scripts_in

FILE = Path(__file__).with_name("minilm.gz")
SIZE, HEADS, GROUP = 384, 12, 64
KNOWN = 20_000  # lines whose meaning is kept, one byte for each number: 8 MB
SCALE = 400  # the numbers are small, so they are stored 400 times as large
AT_ONCE = 200  # word parts that are calculated together: more needs much more memory
TEXTS = 64  # lines whose numbers are in memory at the same time
NEEDS = 90_000_000  # bytes that must be free: it uses up to 62 MB while it reads
_WORD = re.compile(r"[^\W_]+|[^\w\s]|_")


def _gelu(x: np.ndarray) -> np.ndarray:
    """In place, step by step: there are 1,536 numbers for each word part."""
    a = np.abs(x)
    a /= np.float32(2 ** 0.5)
    t = 1 / (1 + np.float32(0.3275911) * a)
    e = np.full_like(t, 1.061405429)
    for factor in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
        e *= t
        e += np.float32(factor)
    e *= t
    a *= a
    np.negative(a, out=a)
    e *= np.exp(a, out=a)
    np.subtract(1, e, out=e)
    e *= np.sign(x)
    e += 1
    x *= e
    x *= np.float32(0.5)
    return x


class Mind:
    def __init__(self, path: Path = FILE) -> None:
        raw = gzip.decompress(path.read_bytes())
        end = 4 + struct.unpack("<I", raw[:4])[0]
        head = json.loads(raw[4:end])
        self._data = np.frombuffer(raw, np.uint8, offset=end)
        self._parts = {(part["name"], part["kind"]): part for part in head["parts"]}
        self._places = {word: place for place, word in enumerate(head["vocab"].split("\n"))}
        self._longest = head["places"]
        self._plain = {
            name: self._half(part["at"], int(np.prod(part["shape"]))).reshape(part["shape"])
            for (name, kind), part in self._parts.items() if kind == "f16"}
        self._known: OrderedDict[str, np.ndarray] = OrderedDict()
        self._question: tuple[str | None, np.ndarray | None] = (None, None)  # the last one
        self._lock = threading.Lock()  # one at a time, so that the memory stays small

    def _half(self, at: int, count: int) -> np.ndarray:
        return np.frombuffer(self._data[at:at + 2 * count].tobytes(), np.float16).astype(np.float32)

    def _weights(self, name: str, rows: list[int] | None = None) -> np.ndarray:
        part, scales = self._parts[name, "q4"], self._parts[name, "scale"]
        count, wide = part["shape"]
        packed = self._data[part["at"]:part["at"] + count * wide // 2].reshape(count, wide // 2)
        scale = self._half(scales["at"], count * wide // GROUP).reshape(count, wide // GROUP)
        if rows is not None:
            packed, scale = packed[rows], scale[rows]
        full = np.empty((len(packed), wide), np.float32)
        full[:, 0::2], full[:, 1::2] = packed & 15, packed >> 4
        full -= 8
        full.reshape(len(packed), -1, GROUP)[:] *= scale[:, :, None]
        return full

    def _words(self, text: str) -> list[int]:
        """The word parts of a text, as BERT finds them."""
        text = "".join(c for c in unicodedata.normalize("NFD", text.lower())
                       if unicodedata.category(c) != "Mn")
        found = [self._places["[CLS]"]]
        for word in _WORD.findall(text):
            parts, start = [], 0
            while start < len(word):
                end = len(word)
                while end > start and ("##" if start else "") + word[start:end] not in self._places:
                    end -= 1
                if end == start:
                    parts = [self._places["[UNK]"]]
                    break
                parts.append(self._places[("##" if start else "") + word[start:end]])
                start = end
            found += parts
            if len(found) >= self._longest:
                break
        return found[:self._longest - 1] + [self._places["[SEP]"]]

    def _level(self, x: np.ndarray, name: str) -> np.ndarray:
        x = x - x.mean(-1, keepdims=True)
        x /= np.sqrt((x * x).mean(-1, keepdims=True) + 1e-12)
        return x * self._plain[f"{name}.weight"] + self._plain[f"{name}.bias"]

    def embed(self, texts: list[str]) -> np.ndarray:
        """One row of length 1 for each text."""
        words = [self._words(text) for text in texts]
        order = sorted(range(len(texts)), key=lambda n: len(words[n]))
        groups: list[list[int]] = []
        for n in order:  # from short to long, so the last one of a group is the longest
            if not groups or (len(groups[-1]) + 1) * len(words[n]) > AT_ONCE:
                groups.append([])
            groups[-1].append(n)
        states, masks = [], []
        for group in groups:
            longest = len(words[group[-1]])
            state = np.zeros((len(group), longest, SIZE), np.float32)
            mask = np.zeros((len(group), longest), bool)
            for row, n in enumerate(group):
                state[row, :len(words[n])] = (self._weights("words", words[n])
                                              + self._plain["places"][:len(words[n])])
                mask[row, :len(words[n])] = True
            states.append(self._level(state, "e.LayerNorm"))
            masks.append(mask)
        for layer in range(6):
            opened = {name: self._weights(f"{layer}.{name}.weight").T for name in (
                "attention.self.query", "attention.self.key", "attention.self.value",
                "attention.output.dense", "intermediate.dense", "output.dense")}
            for n, (x, mask) in enumerate(zip(states, masks)):
                states[n] = self._layer(x, mask, layer, opened)
        result = np.zeros((len(texts), SIZE), np.float32)
        for group, x, mask in zip(groups, states, masks):
            total = (x * mask[:, :, None]).sum(1)
            result[group] = total / np.maximum(np.linalg.norm(total, axis=1, keepdims=True), 1e-9)
        return result

    def _layer(self, x: np.ndarray, mask: np.ndarray, layer: int, opened: dict) -> np.ndarray:
        def dense(name: str, value: np.ndarray) -> np.ndarray:
            return value @ opened[name] + self._plain[f"{layer}.{name}.bias"]

        texts, length, _size = x.shape
        query, key, value = (
            dense(f"attention.self.{name}", x).reshape(texts, length, HEADS, -1).transpose(0, 2, 1, 3)
            for name in ("query", "key", "value"))
        look = query @ key.transpose(0, 1, 3, 2) / np.float32((SIZE // HEADS) ** 0.5)
        look = np.where(mask[:, None, None, :], look, np.float32(-1e9))
        look = np.exp(look - look.max(-1, keepdims=True))
        look /= look.sum(-1, keepdims=True)
        mixed = (look @ value).transpose(0, 2, 1, 3).reshape(texts, length, SIZE)
        x = self._level(x + dense("attention.output.dense", mixed), f"{layer}.attention.output.LayerNorm")
        return self._level(x + dense("output.dense", _gelu(dense("intermediate.dense", x))),
                           f"{layer}.output.LayerNorm")

    def closeness(self, question: str, lines: list[str]) -> np.ndarray:
        """How well each line fits the question: about 0 for nothing in common, 0.7 for an answer."""
        with self._lock:
            new = [line for line in dict.fromkeys(lines) if line not in self._known]
            found = {}
            for at in range(0, len(new), TEXTS):
                some = new[at:at + TEXTS]
                small = np.round(self.embed(some) * SCALE).clip(-127, 127).astype(np.int8)
                found.update(zip(some, small))
            for line in dict.fromkeys(lines):
                if line in self._known:
                    found[line] = self._known.pop(line)
                self._known[line] = found[line]  # the last ones used are kept longest
            while len(self._known) > KNOWN:
                self._known.popitem(last=False)
            if self._question[0] != question:
                self._question = question, self.embed([question])[0]
            wanted = self._question[1]
        return np.array([found[line] for line in lines], np.float32) @ wanted / SCALE


free_memory = None  # set by server.py; a function that says how many bytes are free


@lru_cache(maxsize=1)
def _mind() -> Mind:
    return Mind()


def closeness(question: str, lines: list[str]) -> np.ndarray | None:
    """None when it can't tell: it knows English, and a little of languages with the same letters.
    Also when the memory is short. The search then goes by words."""
    if not lines or not FILE.is_file() or (free_memory and free_memory() < NEEDS):
        return None
    if set(scripts_in([question])) != {"LATIN"} or "LATIN" not in scripts_in(lines):
        return None
    return _mind().closeness(question, lines)
