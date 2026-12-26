# ruff: noqa: S101
from homr.dotted_over_triplet import separate_sixteenths
from homr.music_xml.tokens import group_into_chords
from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import restore_unmarked_triplets
from training.transformer.training_vocabulary import read_token_lines

HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature4/4 . . . . ."""
BARLINE = "barline . . . . ."
SIXTEENTH = "note_16 A4 _ _ _ upper"


def _low(*pitches: str) -> list[str]:
    return [f"note_8 {pitch} _ _ _ lower" for pitch in pitches]


def _read(*lines: str) -> list[EncodedSymbol]:
    return read_token_lines([*HEADER.split("\n"), *lines])


DOTTED = [
    f"note_8. B4 _ _ _ upper&{_low('E2')[0]}",
    *_low("E3"),
    f"{SIXTEENTH}&{_low('G3')[0]}",
]
# Fantaisie-Impromptu, measure 61
MEASURE = [f"note_2 E4 _ _ _ upper&{_low('E2')[0]}", *_low("E3", "A3", "C4", "A3", "E3")]
MEASURE += DOTTED * 2 + [BARLINE]


def test_a_sixteenth_printed_on_the_last_note_of_a_triplet_sounds_after_it() -> None:
    symbols = restore_unmarked_triplets(separate_sixteenths(_read(*MEASURE * 3)))
    chords = [group for group in group_into_chords(symbols) if group.is_notes()][:14]
    starts = [round(float(12 * chord.start), 2) for chord in chords]
    assert starts == [0, 1, 2, 3, 4, 5, 6, 7, 8, 8.25, 9, 10, 11, 11.25]
    low = [s.rhythm for s in symbols if s.position == "lower" and s.rhythm.startswith("note")]
    assert set(low) == {"note_12"}


def test_two_even_notes_against_a_dotted_one_and_a_sixteenth_stay() -> None:
    symbols = _read(
        f"note_8. B4 _ _ _ upper&{_low('E2')[0]}",
        "note_16 E3 _ _ _ lower",
        f"{SIXTEENTH}&note_16 G3 _ _ _ lower",
        BARLINE,
    )
    assert separate_sixteenths(symbols) == symbols


def test_a_sixteenth_which_sounds_with_the_other_hand_stays() -> None:
    symbols = _read(*DOTTED[:1], f"{SIXTEENTH}&{_low('G3')[0]}", BARLINE)
    assert separate_sixteenths(symbols) == symbols


def _four_over_three(*order: str, low: str = "lower") -> list[str]:
    """One beat: h is a sixteenth of the upper voice, l an eighth of the lower one, hl both"""
    notes = {"h": "note_16 A4 _ _ _ upper", "l": f"note_8 E3 _ _ _ {low}"}
    return ["&".join(notes[c] for c in chord) for chord in order]


def _order(symbols: list[EncodedSymbol]) -> list[str]:
    chords = [group for group in group_into_chords(symbols) if group.is_notes()]
    return ["".join(sorted("h" if s.rhythm == "note_16" else "l" for s in c.symbols)) for c in chords]


APART = ["hl", "h", "l", "h", "l", "h"]


def test_the_last_of_four_sixteenths_sounds_after_the_last_note_of_the_triplet() -> None:
    symbols = _read(*_four_over_three("hl", "h", "l", "h", "hl"), BARLINE)
    assert _order(separate_sixteenths(symbols)) == APART


def test_the_second_of_four_sixteenths_sounds_before_the_second_note_of_the_triplet() -> None:
    symbols = _read(*_four_over_three("hl", "hl", "h", "l", "h"), BARLINE)
    assert _order(separate_sixteenths(symbols)) == APART


def test_both_can_be_printed_on_notes_of_the_triplet() -> None:
    symbols = _read(*_four_over_three("hl", "hl", "h", "hl") * 2, BARLINE)
    assert _order(separate_sixteenths(symbols)) == APART * 2


def test_two_sixteenths_for_each_eighth_stay() -> None:
    symbols = _read(*_four_over_three("hl", "h") * 4, BARLINE)
    assert separate_sixteenths(symbols) == symbols


def test_four_over_three_in_one_staff() -> None:
    """Schubert, Impromptu in G flat, measure 36"""
    symbols = _read(
        "note_8 G3 _ _ _ lower&note_16 D2 _ _ _ lower2",
        "note_16 E2 _ _ _ lower2",
        "note_8 E3 _ _ _ lower",
        "note_16 F2 _ _ _ lower2",
        "note_8 C3 _ _ _ lower&note_16 G2 _ _ _ lower2",
        BARLINE,
    )
    assert _order(separate_sixteenths(symbols)) == APART
