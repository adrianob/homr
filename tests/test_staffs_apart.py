# ruff: noqa: S101, PLR2004
from fractions import Fraction

from homr.staffs_apart import time_staffs_apart
from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords
from homr.triplet_restoration import _get_length, _play, _split_into_measures
from training.transformer.training_vocabulary import read_token_lines

HEADER = "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower\nkeySignature_0 . . . . .\n"


def _read(bar: str, meter: str = "4/4") -> list[EncodedSymbol]:
    """h8 is an eighth of the right hand, l8 one of the left one, and + joins them to a chord"""
    pitches = {"h": "C5 _ _ _ upper", "l": "C3 _ _ _ lower"}
    chords = [
        "&".join(f"note_{note[1:]} {pitches[note[0]]}" for note in chord.split("+"))
        for chord in bar.split()
    ]
    lines = f"{HEADER}timeSignature{meter} . . . . .\n" + "\n".join([*chords, "barline . . . . ."])
    return read_token_lines(lines.split("\n"))


def _starts(symbols: list[EncodedSymbol], position: str) -> list[Fraction]:
    """When the notes and rests of a staff start, in quarters"""
    measure = _split_into_measures(symbols)[0]
    return [
        start * 4
        for (start, _), chord in zip(_play(measure), measure, strict=True)
        for voice, _, _ in chord
        if voice == position
    ]


THIRDS = [Fraction(i, 3) for i in range(12)]


def test_an_eighth_printed_on_the_last_note_of_a_triplet() -> None:
    """Chopin, Fantaisie-Impromptu, measure 49"""
    symbols = time_staffs_apart(_read("h2+l8 l8 l8 l8 l8 l8 h4.+l8 l8 l8 l8 l8 h8+l8"))
    assert _starts(symbols, "lower") == THIRDS
    assert _starts(symbols, "upper") == [0, 2, Fraction(7, 2)]
    assert _get_length(_split_into_measures(symbols)[0]) == 1


def test_short_notes_over_triplets() -> None:
    """Chopin, Fantaisie-Impromptu, measure 81"""
    symbols = time_staffs_apart(
        _read("h4.+l8 l8 l8 l8 l8 h32 h32+l8 h32 h32 h4.+l8 l8 l8 l8 l8 h8+l8")
    )
    assert _starts(symbols, "lower") == THIRDS
    assert _starts(symbols, "upper") == [0, 1.5, 1.625, 1.75, 1.875, 2, 3.5]


def test_a_lost_note_of_a_triplet_leaves_a_rest() -> None:
    """Chopin, Fantaisie-Impromptu, measures 47 and 51"""
    symbols = time_staffs_apart(_read("h2+l8 l8 l8 l8 l8 l8 h8+l8 h8+l8 h8+l8 l8 h8+l8"))
    assert _starts(symbols, "lower") == THIRDS
    assert _starts(symbols, "upper") == [0, 2, 2.5, 3, 3.5]
    assert [s.position for s in symbols if s.rhythm == "rest_12"] == ["lower"]


def test_what_stands_before_a_chord_stays_before_it() -> None:
    lines = [
        *HEADER.strip().split("\n"),
        "timeSignature2/4 . . . . .",
        "note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower",
        *["note_8 C3 _ _ _ lower"] * 2,
        "note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower",
        "note_8 C3 _ _ _ lower",
        "note_16G D5 _ _ _ upper",
        "note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower",
        "barline . . . . .",
    ]
    chords = sort_token_chords(time_staffs_apart(read_token_lines(lines)))
    order = [[f"{s.rhythm} {s.position}" for s in chord] for chord in chords]
    at = order.index(["note_16G upper"])
    assert order[at + 1] == ["note_8 upper"]
    assert order[at + 2] == ["note_12 lower"]


def _assert_stays(bar: str, meter: str = "4/4") -> None:
    symbols = _read(bar, meter)
    assert time_staffs_apart(symbols) == symbols


def test_measures_which_work_out_stay() -> None:
    _assert_stays(" ".join(["h8+l8"] * 8))
    _assert_stays("h4.+l8 l8 l8 h8+l8 l8 l8 l8 h8+l8")


def test_measures_in_which_a_hand_does_not_fill_the_meter_stay() -> None:
    _assert_stays("h2+l8 l8 l8 l8 l8 l8 h4+l8 l8 l8 l8 l8 h8+l8")
    _assert_stays("h2+l8 l8 l8 l8 l8 h4.+l8 l8 l8 h8+l8")


def test_notes_which_are_not_almost_together_stay() -> None:
    """The right hand would have to start its last eighth long before the left one its last note"""
    _assert_stays("h2+l8 l8 l8 l8 l8 l8 h4+l8 h4+l8 l8 l8 l8 l8")


def test_compound_meters_stay() -> None:
    _assert_stays("h4.+l8 l8 l8 h4.+l8 l8 l8", "6/8")
