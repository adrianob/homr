import unittest

from homr.music_xml.tokens import group_into_chords
from homr.transformer.vocabulary import EncodedSymbol

# ruff: noqa: S101


def _read(*chords: str) -> list[tuple[float, list[str]]]:
    """Each chord is a list of rhythm:pitch:position. Returns starts in quarters and voices."""
    symbols: list[EncodedSymbol] = []
    for chord in chords:
        for index, text in enumerate(chord.split()):
            rhythm, pitch, position = text.split(":")
            if index:
                symbols.append(EncodedSymbol("chord"))
            symbols.append(EncodedSymbol(rhythm, pitch, position=position))
    return [
        (float(g.start * 4), sorted(f"{s.pitch}:{s.position}" for s in g.symbols))
        for g in group_into_chords(symbols)
    ]


MEASURE = ["note_2.:A4:upper note_2.:D2:lower", "barline:.:."]


class TestVoiceOfChord(unittest.TestCase):
    def test_top_note_of_a_chord_read_as_the_voice_which_still_sounds(self) -> None:
        """Satie's first Gymnopedie: a melody note is held over a chord on the second beat."""
        result = _read(
            "note_2.:A4:upper rest_4:_:upper2 note_2.:D2:lower",
            "note_2:F4:upper note_2:C4:upper2 note_2:A3:upper2",
            "barline:.:.",
            *MEASURE * 2,
        )
        assert result[1] == (1.0, ["A3:upper2", "C4:upper2", "F4:upper2"])

    def test_a_line_which_shares_the_voice_of_a_held_note_starts_beside_it(self) -> None:
        """Clair de lune: a held bass, a sextuplet and chords, but only two voices for them."""
        result = _read(
            "note_4:G5:upper note_2.:A1:lower2 rest_4:_:lower",
            "note_4:G5:upper note_4:G3:lower2",
            "note_4:A5:upper note_4:A3:lower2 note_4:C4:lower",
            "barline:.:.",
            *MEASURE * 2,
        )
        assert [start for start, _ in result[:4]] == [0, 1, 2, 3]

    def test_a_note_of_another_length_keeps_its_voice(self) -> None:
        result = _read(
            "note_2.:A4:upper rest_4:_:upper2 note_2.:D2:lower",
            "note_4:F4:upper note_2:C4:upper2 note_2:A3:upper2",
            "barline:.:.",
            *MEASURE * 2,
        )
        assert result[1] == (1.0, ["A3:upper2", "C4:upper2", "F4:upper"])

    def test_a_measure_which_stays_too_long_is_left_alone(self) -> None:
        result = _read(
            "note_2.:A4:upper rest_4:_:upper2 note_2.:D2:lower",
            "note_2:F4:upper note_2:C4:upper2",
            "note_1:G4:upper note_1:E4:upper2",
            "barline:.:.",
            *MEASURE * 2,
        )
        assert result[1] == (3.0, ["C4:upper2", "F4:upper"])

    def test_voices_which_are_both_free_stay(self) -> None:
        result = _read(
            "note_4:A4:upper rest_4:_:upper2 note_2.:D2:lower", "note_2:F4:upper note_2:C4:upper2"
        )
        assert result[1] == (1.0, ["C4:upper2", "F4:upper"])


if __name__ == "__main__":
    unittest.main()
