# ruff: noqa: S101
import math

from homr.likely_measures import restore_likely_measures
from homr.transformer.vocabulary import EncodedSymbol


def _symbol(
    rhythm: str, pitch: str = "C5", position: str = "upper", **others: float
) -> EncodedSymbol:
    """A symbol which could have been others, with these probabilities"""
    symbol = EncodedSymbol(rhythm, pitch, "_", "_", "_", position)
    chances = {rhythm: 1 - sum(others.values()), **others}
    symbol.options = [[(name.replace("dot", "."), math.log(p)) for name, p in chances.items()]]
    return symbol


def _plain(rhythm: str) -> EncodedSymbol:
    return EncodedSymbol(rhythm, ".", ".", ".", ".", ".")


def _read(*bar: EncodedSymbol) -> list[str]:
    """What becomes of this bar in the middle of a few others in 3/4"""
    other = [*(_symbol("note_4") for _ in range(3)), _plain("barline")]
    clef = EncodedSymbol("clef_G2", ".", ".", ".", ".", "upper")
    head = [clef, _plain("timeSignature/4"), *other, *other]
    result = restore_likely_measures([*head, *bar, _plain("barline"), *other, *other])
    return [s.rhythm for s in result[len(head) : -len(other) * 2 - 1]]


def test_the_note_which_was_doubtful_makes_the_measure_whole() -> None:
    bar = _symbol("note_4"), _symbol("note_8", note_4=0.3), _symbol("note_4")
    assert _read(*bar) == ["note_4"] * 3


def test_a_full_measure_is_left_alone() -> None:
    bar = _symbol("note_4"), _symbol("note_4", note_8=0.4), _symbol("note_4")
    assert _read(*bar) == ["note_4"] * 3


def test_nothing_is_changed_if_the_transformer_was_sure() -> None:
    bar = _symbol("note_4"), _symbol("note_8"), _symbol("note_4")
    assert _read(*bar) == ["note_4", "note_8", "note_4"]


def test_nothing_is_changed_if_two_readings_are_as_likely() -> None:
    bar = _symbol("note_4"), _symbol("note_8", note_4=0.3), _symbol("note_8", note_4=0.3)
    other = _symbol("note_8", note_4=0.3)
    assert _read(*bar, other) == ["note_4", "note_8", "note_8", "note_8"]


def test_the_notes_of_a_tuplet_change_together() -> None:
    first = _symbol("note_8", note_12=0.2)
    bar = _symbol("note_2"), first, _symbol("note_8"), _symbol("note_8")
    assert _read(*bar) == ["note_2"] + ["note_12"] * 3


def test_a_doubtful_chord_is_parted() -> None:
    chord = _symbol("chord", pitch=".", note_4=0.3)
    bar = _symbol("note_4"), chord, _symbol("note_4", "E5"), _symbol("note_4")
    assert _read(*bar) == ["note_4"] * 3


def test_notes_which_may_be_a_chord_are_joined() -> None:
    bar = [_symbol("note_4"), _symbol("note_4"), _symbol("note_4", chord=0.3), _symbol("note_4")]
    bar[1].options = [[("note_4", 0.0)]]
    assert _read(*bar) == ["note_4", "note_4", "chord", "note_4", "note_4"]
