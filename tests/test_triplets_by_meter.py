# ruff: noqa: S101, PLR2004
from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import restore_unmarked_triplets
from training.transformer.training_vocabulary import read_token_lines

HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature{} . . . . ."""
BOTH_HANDS = "note_{0} C5 _ _ _ upper&note_{0} C3 _ _ _ lower"
BARLINE = "barline . . . . ."


def _bar(value: int, count: int) -> str:
    return "\n".join([BOTH_HANDS.format(value)] * count + [BARLINE])


def _values(meter: str, *bars: str) -> list[list[str]]:
    lines = "\n".join((HEADER.format(meter), *bars)).split("\n")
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
