import unittest

import cv2
import numpy as np

from homr.headless_notes import correct_headless_notes
from homr.model import Staff, StaffPoint
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

UNIT = 16
TOP = 200
X = 300
# Steps above the upper line of a bass staff, A3
STEPS = {"C4": 2, "E4": 4, "G4": 6}


def build_staff() -> Staff:
    lines = [float(TOP + i * UNIT) for i in range(5)]
    return Staff([StaffPoint(x, lines, 0) for x in range(20, 580, 20)])


def build_page(*heads: str, hollow: bool = True) -> NDArray:
    """A bass staff with a chord on three ledger lines"""
    page = np.full((400, 600), 255, dtype=np.uint8)
    for i in range(5):
        page[TOP + i * UNIT - 1 : TOP + i * UNIT + 1, 20:580] = 0
    for i in (1, 2, 3):
        page[TOP - i * UNIT - 1 : TOP - i * UNIT + 1, X - 16 : X + 16] = 0
    for head in heads:
        at = (X, TOP - STEPS[head] * UNIT // 2)
        cv2.ellipse(page, at, (10, 7), -20, 0, 360, (0,), 3 if hollow else -1)
    cv2.line(page, (X - 9, TOP - 3 * UNIT), (X - 9, TOP + 4 * UNIT), (0,), 2)
    return page


def correct(page: NDArray, *notes: tuple[str, str], x: float = X) -> list[tuple[str, str]]:
    symbols = [EncodedSymbol("clef_F4", position="upper")]
    for i, (rhythm, pitch) in enumerate(notes):
        symbols += [EncodedSymbol("chord")] if i else []
        symbols.append(EncodedSymbol(rhythm, pitch, "_", position="upper", coordinates=(x, 0)))
    symbols.append(EncodedSymbol("barline"))
    result = correct_headless_notes(page, build_staff(), symbols, lambda s: s.coordinates)
    return [(s.rhythm, s.pitch) for s in result[1:-1]]


class TestHeadlessNotes(unittest.TestCase):
    def test_a_ledger_line_alone_is_not_a_note(self) -> None:
        page = build_page("E4", "G4")
        read = correct(page, ("note_2", "G4"), ("note_2", "E4"), ("note_2", "C4"))
        self.assertEqual([p for r, p in read if r != "chord"], ["G4", "E4"])
        self.assertEqual(len(read), 3)

    def test_the_other_voice_keeps_its_length(self) -> None:
        # The half notes are also the first of the eighths under the beam
        page = build_page("E4", "G4")
        read = correct(page, ("note_2.", "G4"), ("note_2.", "E4"), ("note_8", "C4"))
        self.assertEqual(read[-1], ("note_8", "E4"))
        self.assertEqual(len(read), 5)

    def test_notes_with_heads_stay(self) -> None:
        notes = ("note_2", "G4"), ("note_2", "E4"), ("note_2", "C4")
        for hollow in (True, False):
            read = correct(build_page("C4", "E4", "G4", hollow=hollow), *notes)
            self.assertEqual([n for n in read if n[0] != "chord"], list(notes))

    def test_a_chord_seen_elsewhere_stays(self) -> None:
        notes = ("note_2", "G4"), ("note_2", "C4")
        read = correct(build_page("E4", "G4"), *notes, x=X + 120)
        self.assertEqual([n for n in read if n[0] != "chord"], list(notes))
