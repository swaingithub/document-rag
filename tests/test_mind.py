"""The small search AI: what it says, what it leaves to the word search, and its memory."""

import numpy as np
import pytest

import mind
from retrieval import Chunk, focus
import meaning

LINES = ["In areas with hard water, use descaler every three months.",
         "Remove the four transport bolts from the back.",
         "The drum holds 7 kilograms of cotton or 3 kilograms of synthetics.",
         "Leave the door ajar after washing to prevent bad smells."]

pytestmark = pytest.mark.skipif(not mind.FILE.is_file(), reason="the search AI isn't here")


def test_finds_what_is_said_in_other_words():
    close = mind.closeness("How do I get rid of limescale?", LINES)
    assert close.argmax() == 0 and close.shape == (4,)
    assert mind.closeness("How much laundry fits in?", LINES).argmax() == 2


def test_the_same_numbers_alone_together_and_from_memory():
    ai = mind.Mind()
    together = ai.embed(LINES)
    alone = np.concatenate([ai.embed([line]) for line in LINES])
    assert np.allclose(together, alone, atol=1e-4)
    assert np.allclose(np.linalg.norm(together, axis=1), 1, atol=1e-4)
    first = ai.closeness("Why does it smell?", LINES)
    assert np.allclose(first, ai.closeness("Why does it smell?", LINES))
    assert len(ai._known) == 4


def test_keeps_only_the_lines_used_last(monkeypatch):
    monkeypatch.setattr(mind, "KNOWN", 2)
    ai = mind.Mind()
    ai.closeness("Bolts?", LINES[:2])
    ai.closeness("Bolts?", LINES[1:3])
    assert list(ai._known) == LINES[1:3]


def test_strange_texts():
    ai = mind.Mind()
    rows = ai.embed(["", "   ", "x" * 5_000, "🙂 €", "word " * 400])
    assert np.isfinite(rows).all()


def test_leaves_other_languages_and_full_memory_to_the_word_search(monkeypatch):
    assert mind.closeness("किराया कितना है?", LINES) is None
    assert mind.closeness("How much is the rent?", ["किराया 18,500 रुपये है।"]) is None
    monkeypatch.setattr(mind, "free_memory", lambda: mind.NEEDS - 1)
    assert mind.closeness("How much laundry fits in?", LINES) is None
    monkeypatch.setattr(mind, "free_memory", lambda: mind.NEEDS + 1)
    assert mind.closeness("How much laundry fits in?", LINES) is not None


@pytest.mark.skipif(meaning.table() is None, reason="needs the word table")
def test_focus_sends_the_line_that_answers():
    text = "\n".join([*LINES, *(f"Part {n} of the guide is about spare part number {n}00."
                                for n in range(2, 30))])
    found = focus("How do I get rid of limescale?", [(Chunk(text, "guide.txt", 1), 1.0)],
                  letters=300, table=meaning.table(), floor=0.7, least=0, between="\n")
    assert "descaler" in found[0][0].text and len(found[0][0].text) <= 300
