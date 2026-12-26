# ruff: noqa: S101
from homr.duplets import restore_duplets
from homr.transformer.vocabulary import EncodedSymbol
from training.transformer.training_vocabulary import read_token_lines

HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature{} . . . . ."""
BARLINE = "barline . . . . ."


def _beamed(count: int, value: int = 8) -> list[str]:
    beams = ["beamStart", *["beamContinue"] * (count - 2), "beamStop"]
    return [f"note_{value} C5 _ _ {beam} upper" for beam in beams]


def _read(meter: str | None, *bars: list[str]) -> list[EncodedSymbol]:
    lines = HEADER.format(meter).split("\n") if meter else []
    for bar in bars:
        lines += [*bar, BARLINE]
    return read_token_lines(lines)


def _upper(symbols: list[EncodedSymbol]) -> list[str]:
    return [
        s.rhythm
        for s in symbols
        if s.position == "upper" and s.rhythm.startswith(("note", "rest"))
    ]


THREE = ["note_8"] * 3
TWO = ["note_8."] * 2
QUARTER = "note_4. C5 _ _ _ upper"


def test_pairs_fill_the_beats_of_a_compound_meter() -> None:
    bar = _beamed(3) + _beamed(2) + _beamed(2)
    assert _upper(restore_duplets(_read("9/8", bar))) == THREE + TWO + TWO


def test_a_rest_and_a_note_can_be_a_duplet() -> None:
    bar = ["rest_8 _ _ _ _ upper", "note_8 C5 _ _ _ upper", *_beamed(3), *_beamed(3)]
    expected = ["rest_8.", "note_8."] + THREE + THREE
    assert _upper(restore_duplets(_read("9/8", bar))) == expected


def test_a_long_beam_is_a_row_of_duplets_as_a_whole() -> None:
    assert _upper(restore_duplets(_read("9/8", _beamed(6)))) == TWO * 3


def test_a_bar_which_is_full_stays() -> None:
    bar = ["rest_8 _ _ _ _ upper", *_beamed(2), *_beamed(3), QUARTER]
    symbols = _read("9/8", bar)
    assert _upper(restore_duplets(symbols)) == _upper(symbols)


def test_a_bar_which_duplets_do_not_fill_stays() -> None:
    symbols = _read("9/8", _beamed(3) + _beamed(2))
    assert _upper(restore_duplets(symbols)) == _upper(symbols)


def test_simple_meters_have_none() -> None:
    symbols = _read("3/4", _beamed(2) + _beamed(2))
    assert _upper(restore_duplets(symbols)) == _upper(symbols)


def test_notes_of_the_other_hand_stay() -> None:
    bar = [f"{note}&note_4. C3 _ _ _ lower" for note in _beamed(2)[:1]] + _beamed(2)[1:]
    bar += [f"{note}&note_4. C3 _ _ _ lower" for note in _beamed(3)[:1]] + _beamed(3)[1:]
    result = restore_duplets(_read("6/8", bar))
    assert _upper(result) == TWO + THREE
    assert [s.rhythm for s in result if s.position == "lower" and "note" in s.rhythm] == [
        "note_4."
    ] * 2


def test_without_a_signature_most_bars_tell_the_meter() -> None:
    full = [_beamed(3) * 3] * 3
    short = _beamed(3) + _beamed(2) + [QUARTER]
    assert _upper(restore_duplets(_read(None, *full, short)))[-6:] == THREE + TWO + ["note_4."]


def test_a_note_with_half_a_beam_is_no_duplet() -> None:
    bar = ["rest_8 _ _ _ _ upper", "note_8 C5 _ _ beamStop upper", QUARTER, QUARTER]
    symbols = _read("9/8", bar)
    assert _upper(restore_duplets(symbols)) == _upper(symbols)


def test_an_incomplete_voice_follows_the_duplets_it_sounds_with() -> None:
    # The rest of the lower voice was read as one of another voice
    low = "note_8 C3 _ _ {} lower"
    three = [low.format(beam) for beam in ("beamStart", "beamContinue", "beamStop")] * 2
    first = ["rest_8 _ _ _ _ upper&rest_8 _ _ _ _ lower2"]
    first += ["note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower"]
    bar = first + [f"{u}&{lo}" for u, lo in zip(_beamed(3) * 2, three, strict=True)]
    result = restore_duplets(_read("9/8", bar))
    assert _upper(result) == ["rest_8.", "note_8."] + THREE * 2
    lower = [s.rhythm for s in result if s.position.startswith("lower") and "_8" in s.rhythm]
    assert lower == ["rest_8.", "note_8."] + THREE * 2


def test_three_eighths_against_a_duplet_stay() -> None:
    low = [f"note_8 C3 _ _ {beam} lower" for beam in ("beamStart", "beamContinue", "beamStop")]
    up = _beamed(2)
    bar = [f"{up[0]}&{low[0]}", low[1], up[1], low[2]]
    bar += [f"{QUARTER}&note_4. C3 _ _ _ lower"]
    result = restore_duplets(_read("6/8", bar))
    assert _upper(result) == [*TWO, "note_4."]
    assert [s.rhythm for s in result if s.position == "lower" and "note" in s.rhythm][:3] == THREE


def test_a_rest_beside_the_rest_of_a_duplet_lasts_as_long() -> None:
    first = "rest_8 _ _ _ _ upper&note_2. C2 _ _ _ lower2&rest_8 _ _ _ _ lower2"
    bar = [first, "note_8 C5 _ _ _ upper", *_beamed(3), *_beamed(3)]
    result = restore_duplets(_read("9/8", bar))
    assert [s.rhythm for s in result if s.position == "lower2"] == ["note_2.", "rest_8."]


SIX_IN_THE_TIME_OF_NINE = "\n".join(
    (
        "rest_8 _ _ _ _ upper&note_2. B1 _ _ _ lower",
        "note_8 G5 _ _ beamStart upper&note_8 G3 _ _ beamStart lower",
        "note_8 A5 _ _ beamContinue upper&note_8 A3 _ _ beamContinue lower",
        "note_8 D6 _ _ beamContinue upper&note_8 D4 _ _ beamContinue lower",
        "note_8 B5 _ _ beamContinue upper&note_8 B3 _ _ beamContinue lower",
        "note_8 G5 _ _ beamStop upper&note_8 G3 _ _ beamStop lower",
        "barline . . . . .",
    )
)


def _by_position(position: str) -> list[str]:
    header = "clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower\ntimeSignature9/8 . . . . .\n"
    symbols = read_token_lines((header + SIX_IN_THE_TIME_OF_NINE).split("\n"))
    result = [s for s in restore_duplets(symbols) if s.position == position]
    return [s.rhythm for s in result if s.rhythm.startswith(("note", "rest"))]


def test_a_rest_before_a_beam_can_be_part_of_its_duplets() -> None:
    assert _by_position("upper") == ["rest_8."] + ["note_8."] * 5


def test_a_beam_which_moves_with_duplets_is_in_duplets_whatever_else_its_voice_holds() -> None:
    assert _by_position("lower") == ["note_2."] + ["note_8."] * 5


def test_a_quarter_beside_duplets_which_ends_with_one_of_them_belongs_to_them() -> None:
    bar = _beamed(6)
    bar[0] += "&note_2. A2 _ _ _ lower"
    bar[2] += "&note_4 E4 _ _ _ lower2"
    bar[4] += "&note_4 G4 _ _ _ lower2"
    result = restore_duplets(_read("9/8", bar))
    assert _upper(result) == TWO * 3
    assert [s.rhythm for s in result if s.position == "lower2"] == ["note_4."] * 2
