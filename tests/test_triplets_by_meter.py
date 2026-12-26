# ruff: noqa: S101, PLR2004
from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import restore_unmarked_triplets
from training.transformer.training_vocabulary import read_token_lines

NO_METER = "\n".join(("clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower", "keySignature_0 . . . . ."))
HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature{} . . . . ."""
BOTH_HANDS = "note_{0} C5 _ _ _ upper&note_{0} C3 _ _ _ lower"
BARLINE = "barline . . . . ."


def _bar(value: int, count: int) -> str:
    return "\n".join([BOTH_HANDS.format(value)] * count + [BARLINE])


def _values(meter: str | None, *bars: str) -> list[list[str]]:
    header = HEADER.format(meter) if meter else NO_METER
    lines = "\n".join((header, *bars)).split("\n")
    result: list[list[str]] = [[]]
    for symbol in restore_unmarked_triplets(read_token_lines(lines)):
        if symbol.rhythm == "barline":
            result.append([])
        elif symbol.rhythm.startswith("note") and symbol.position == "upper":
            result[-1].append(symbol.rhythm)
    return result[:-1]


def test_both_hands_in_triplets_fill_the_meter() -> None:
    bars = [_bar(8, 12)] * 3
    assert _values("2/2", *bars) == [["note_12"] * 12] * 3


def test_bars_which_fit_the_meter_stay() -> None:
    bars = [_bar(8, 12)] * 3
    assert _values("12/8", *bars) == [["note_8"] * 12] * 3


def test_a_long_bar_which_triplets_do_not_explain_stays() -> None:
    bars = [_bar(8, 11)] * 3
    assert _values("2/2", *bars) == [["note_8"] * 11] * 3


def test_one_long_bar_is_a_misreading_not_triplets() -> None:
    bars = [_bar(8, 12), _bar(4, 4), _bar(4, 4)]
    assert _values("4/4", *bars)[0] == ["note_8"] * 12


def test_without_a_time_signature_nothing_changes() -> None:
    lines = "\n".join([_bar(8, 12)] * 3).split("\n")
    symbols = read_token_lines(lines)
    result = restore_unmarked_triplets(symbols)
    assert [s.rhythm for s in result] == [s.rhythm for s in symbols]


def test_the_meter_can_change() -> None:
    change = EncodedSymbol("timeSignature6/8")
    lines = [_bar(8, 12)] * 3
    symbols = read_token_lines("\n".join((HEADER.format("4/4"), *lines)).split("\n"))
    symbols += [change, *read_token_lines(_bar(8, 6).split("\n"))]
    result = [s.rhythm for s in restore_unmarked_triplets(symbols) if s.rhythm.startswith("note")]
    assert result == ["note_12"] * 72 + ["note_8"] * 12


def test_without_a_time_signature_most_bars_tell_the_length() -> None:
    bars = [_bar(4, 4)] * 5 + [_bar(8, 12)] * 3
    assert _values(None, *bars)[5:] == [["note_12"] * 12] * 3


def test_a_signature_which_most_bars_contradict_was_misread() -> None:
    bars = [_bar(2, 4)] * 5 + [_bar(8, 24)] * 3
    assert _values("4/4", *bars) == [["note_2"] * 4] * 5 + [["note_12"] * 24] * 3


def test_triplets_which_fill_the_bar_come_before_those_which_only_help() -> None:
    # The left hand shows with its quarters that one beat is a triplet, but all of them are
    left = "note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower\n" + "\n".join(["note_8 C5 _ _ _ upper"] * 2)
    bar = "\n".join([left, *[BOTH_HANDS.format(8)] * 9, BARLINE])
    assert _values("4/4", *[bar] * 3) == [["note_12"] * 12] * 3


BASS_UNDER_TRIPLET = """note_12 C4 _ _ _ upper&note_{} C3 _ _ _ upper2
note_12 E4 _ _ _ upper
rest_8 _ _ _ _ upper2
note_12 G4 _ _ _ upper"""


def _rhythms(meter: str, *beats: str) -> list[str]:
    lines = "\n".join((HEADER.format(meter), *beats, BARLINE)).split("\n")
    symbols = restore_unmarked_triplets(read_token_lines(lines))
    return [s.rhythm for s in symbols if s.position == "upper2"]


def test_a_plain_bass_note_under_a_triplet_is_not_part_of_it() -> None:
    assert _rhythms("2/4", *[BASS_UNDER_TRIPLET.format(12)] * 2) == ["note_8", "rest_8"] * 2


def test_a_measure_which_fits_keeps_its_triplets() -> None:
    assert _rhythms("2/4", *[BASS_UNDER_TRIPLET.format(8)] * 2) == ["note_8", "rest_8"] * 2
    lines = "\n".join(["note_12 C4 _ _ _ upper"] * 3 + ["note_8 C4 _ _ _ upper"] * 2)
    symbols = read_token_lines("\n".join((HEADER.format("2/4"), lines, BARLINE)).split("\n"))
    assert [s.rhythm for s in restore_unmarked_triplets(symbols)] == [s.rhythm for s in symbols]


def test_plain_notes_which_do_not_make_the_measure_fit_stay() -> None:
    assert _rhythms("3/4", *[BASS_UNDER_TRIPLET.format(12)] * 2) == ["note_12", "rest_8"] * 2


def test_without_a_time_signature_bars_vote_with_all_lengths_they_can_have() -> None:
    odd = [_bar(8, 9), _bar(8, 7)]
    bars = [_bar(4, 4)] * 2 + [_bar(8, 12)] * 3 + odd
    expected = [["note_4"] * 4] * 2 + [["note_12"] * 12] * 3 + [["note_8"] * 9, ["note_8"] * 7]
    assert _values(None, *bars) == expected


def test_bars_which_can_all_have_two_lengths_stay_as_read() -> None:
    assert _values(None, *[_bar(8, 12)] * 5) == [["note_8"] * 12] * 5
