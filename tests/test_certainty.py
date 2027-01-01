# ruff: noqa: S101
import math

import numpy as np

from homr.certainty import describe, remember_chords
from homr.transformer.decoder_inference import best_choices
from homr.transformer.vocabulary import EncodedSymbol


def _symbol(rhythm: dict[str, float], pitch: dict[str, float]) -> EncodedSymbol:
    symbol = EncodedSymbol(next(iter(rhythm)), next(iter(pitch)), "_", "_", "_", "upper")
    heads = [rhythm, pitch, {"_": 1.0}, {"upper": 1.0}, {"_": 1.0}, {"_": 0.4, "slurStop": 0.6}]
    symbol.options = [[(name, math.log(p)) for name, p in head.items()] for head in heads]
    return symbol


def test_the_best_choices_of_a_head() -> None:
    logits = np.array([0.0, 3.0, 1.0, -20.0], dtype=np.float32)
    found = best_choices(logits, {0: "a", 1: "b", 2: "c", 3: "d"})
    assert [name for name, _ in found] == ["b", "c", "a"]
    assert abs(sum(math.exp(p) for _, p in found) - 1) < 1e-6  # noqa: PLR2004


def test_a_note_says_how_likely_it_and_another_one_of_the_chord_are() -> None:
    notes = [
        _symbol({"note_4": 0.9, "rest_4": 0.1}, {"C5": 0.7, "D5": 0.3}),
        _symbol({"chord": 0.8, "note_4": 0.2}, {".": 1.0}),
        _symbol({"note_4": 1.0}, {"E5": 1.0}),
        _symbol({"note_8": 0.75, "chord": 0.25}, {"F5": 1.0}),
    ]
    remember_chords(notes)
    expected = "there: 0.90 value: 1.00 pitch: 0.70 D5 0.30 lift: 1.00 stops: 0.60 "
    assert describe(notes[0], 0) == expected
    assert describe(notes[1], 0) == ""
    expected = "there: 0.80 more: 0.25 value: 1.00 pitch: 1.00 lift: 1.00 stops: 0.60 "
    assert describe(notes[2], 0) == expected


def test_other_pitches_are_shifted_as_the_note_is() -> None:
    note = _symbol({"note_4": 1.0}, {"C5": 0.7, "D5": 0.3})
    assert "pitch: 0.70 D6 0.30" in describe(note, 1)


def test_nothing_is_said_of_notes_from_elsewhere() -> None:
    assert describe(EncodedSymbol("note_4", "C5", "_", "_", "_", "upper"), 0) == ""
