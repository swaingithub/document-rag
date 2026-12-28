"""Documents in less space, without losing a letter.

On disk, each passage is zipped with the help of the passages before it in the
same file, because a document repeats its own words. Never with the help of
another file: when a file is deleted, nothing of it may stay anywhere.
"""

from __future__ import annotations

import json
import zlib

ENOUGH = 32_000  # bytes of earlier text that help; zlib can't look back further
_ZIPPED = b"\x01"  # passages from earlier versions are plain JSON and start with {


def squash(raw: bytes, words: bytes = b"") -> bytes:
    """Zip ``raw``. ``words`` is text that is likely to come up in it again."""
    options = (9, zlib.DEFLATED, -15, 9, zlib.Z_DEFAULT_STRATEGY)
    zipper = zlib.compressobj(*options, words) if words else zlib.compressobj(*options)
    return zipper.compress(raw) + zipper.flush()


def unsquash(blob: bytes, words: bytes = b"") -> bytes:
    unzipper = zlib.decompressobj(-15, words) if words else zlib.decompressobj(-15)
    return unzipper.decompress(blob) + unzipper.flush()


class FileZip:
    """Zips or unzips the passages of one file. They must come in their order."""

    def __init__(self) -> None:
        self._words = b""

    @property
    def full(self) -> bool:
        """Whether later passages no longer depend on the ones before them."""
        return len(self._words) >= ENOUGH

    def _remember(self, raw: bytes) -> None:
        if not self.full:
            self._words += raw

    def pack(self, value) -> bytes:
        raw = json.dumps(value, ensure_ascii=False).encode()
        blob = _ZIPPED + squash(raw, self._words)
        self._remember(raw)
        return blob

    def unpack(self, blob: bytes):
        raw = unsquash(blob[1:], self._words) if blob[:1] == _ZIPPED else blob
        self._remember(raw)
        return json.loads(raw)


class ZippedChunk:
    """A passage kept zipped in memory; ``text`` unzips it each time.

    Used like ``Chunk``. ``words`` is shared by all passages of a workspace and
    goes when the workspace leaves memory or its documents change.
    """

    __slots__ = ("_blob", "_words", "filename", "page", "chunk_id", "url", "section")

    def __init__(self, chunk, words: bytes, names: dict[str, str]) -> None:
        self._blob, self._words = squash(chunk.text.encode(), words), words
        # The same file name for a thousand passages is one string.
        self.filename = names.setdefault(chunk.filename, chunk.filename)
        self.url = names.setdefault(chunk.url, chunk.url)
        self.section = names.setdefault(chunk.section, chunk.section)
        self.page, self.chunk_id = chunk.page, chunk.chunk_id

    @property
    def text(self) -> str:
        return unsquash(self._blob, self._words).decode()

    def __eq__(self, other) -> bool:
        fields = ("filename", "page", "chunk_id", "url", "section", "text")
        return all(getattr(self, name) == getattr(other, name, None) for name in fields)

    __hash__ = None  # like Chunk

    @property
    def zipped_bytes(self) -> int:
        return len(self._blob)
