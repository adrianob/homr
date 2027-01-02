import unittest

from homr.transformer.stuck import is_stuck
from homr.transformer.vocabulary import EncodedSymbol


def symbols(text: str) -> list[EncodedSymbol]:
    out = []
    for word in text.split():
        rhythm, _, pitch = word.partition(":")
        out.append(EncodedSymbol(rhythm, pitch or ".", ".", ".", ".", "upper"))
    return out


class TestStuck(unittest.TestCase):
    def test_same_note_in_a_chord_without_end(self) -> None:
        self.assertTrue(is_stuck(symbols("clef_G2 note_8:E3 " + "chord note_8:E3 " * 20)))

    def test_same_chord_without_a_bar_line(self) -> None:
        self.assertTrue(is_stuck(symbols("note_8:E4 chord note_8:E2 " * 100)))

    def test_repeated_chords_in_bars(self) -> None:
        bar = "note_16:E4 chord note_16:C4 chord note_16:G3 " * 16 + "barline "
        self.assertFalse(is_stuck(symbols(bar * 5)))

    def test_big_chord_in_both_hands(self) -> None:
        chord = " chord ".join(f"note_4:{p}{o}" for o in (2, 3, 4, 5) for p in "CEG")
        self.assertFalse(is_stuck(symbols(f"{chord} barline {chord} barline")))
