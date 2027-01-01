# ruff: noqa: S101
from homr.transformer.vocabulary import EncodedSymbol
from homr.tremolos import share_tremolos
from training.transformer.training_vocabulary import read_token_lines

HEADER = ["clef_G2 _ _ _ _ upper", "timeSignature3/4 . . . . ."]
BAR = ["note_4 C5 _ _ _ upper"] * 3
LINE = "barline . . . . ."


def _rhythms(*bar: str) -> list[str]:
    """Of this bar after two others in 3/4"""
    lines = [*HEADER, *BAR, LINE, *BAR, LINE, *bar, LINE]
    symbols: list[EncodedSymbol] = share_tremolos(read_token_lines(lines))
    return [s.rhythm for s in symbols if s.rhythm.startswith("note")][6:]


def test_two_chords_share_the_time_of_one() -> None:
    bar = "note_4 C5 _ _ _ upper", "note_2 D5 _ tremolo _ upper", "note_2 F5 _ tremolo _ upper"
    assert _rhythms(*bar) == ["note_4"] * 3
    bar = "note_2. D5 _ tremolo _ upper", "note_2. F5 _ _ _ upper"
    assert _rhythms(*bar) == ["note_4."] * 2


def test_repeated_notes_keep_theirs() -> None:
    bar = "note_2. D5 _ tremolo _ upper", "note_2. D5 _ tremolo _ upper"
    assert _rhythms(*bar) == ["note_2."] * 2


def test_notes_which_fill_the_measure_keep_theirs() -> None:
    bar = "note_4. D5 _ tremolo _ upper", "note_4. F5 _ tremolo _ upper"
    assert _rhythms(*bar) == ["note_4."] * 2
