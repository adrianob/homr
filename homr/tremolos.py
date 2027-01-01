"""
Two chords played by turns, a tremolo between them, are both written with the value of the whole:
two half notes joined by beams last as long as one. Read one after the other, they take twice
the time, which pushes the rest of the measure aside. Where a voice only fills its measure if
they share the time, each gets half of it.

The transformer marks both chords as tremolo, or one of them.
"""

import copy
from fractions import Fraction

from homr.duplets import _get_voice, _length
from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords
from homr.triplet_restoration import (
    _correct_meters,
    _ends_measure,
    _find_meters,
    _get_length,
    _split_into_measures,
)

_VOICES = ("upper", "upper2", "lower", "lower2")
# Shorter notes aren't joined like that
_SHORTEST = Fraction(1, 8)

_Chord = list[EncodedSymbol]


def share_tremolos(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Takes the symbols of one voice of a page and returns them with these chords halved."""
    if not any("tremolo" in symbol.articulation for symbol in symbols):
        return symbols
    lengths = [_get_length(measure) for measure in _split_into_measures(symbols)]
    meters = _correct_meters(_find_meters(symbols), lengths)
    measures: list[list[_Chord]] = [[]]
    for chord in sort_token_chords(symbols):
        if _ends_measure(chord):
            measures.append([])
        else:
            measures[-1].append(chord)
    halved: set[int] = set()
    for measure, meter in zip(measures, meters, strict=True):
        if meter is None:
            continue
        for name in _VOICES:
            voice = _get_voice(measure, name)
            pairs = _find_pairs(voice)
            too_long = sum(map(_length, voice), Fraction(0)) - meter
            if pairs and too_long == sum((_length(first) for first, _ in pairs), Fraction(0)):
                halved.update(id(s) for pair in pairs for chord in pair for s in chord)
    return [_halve(symbol) if id(symbol) in halved else symbol for symbol in symbols]


def _find_pairs(voice: list[_Chord]) -> list[tuple[_Chord, _Chord]]:
    pairs = []
    at = 0
    while at + 1 < len(voice):
        first, second = voice[at], voice[at + 1]
        values = {symbol.rhythm for symbol in first + second}
        is_marked = any("tremolo" in symbol.articulation for symbol in first + second)
        is_pair = is_marked and len(values) == 1 and first[0].rhythm.startswith("note")
        if is_pair and _length(first) >= _SHORTEST and _pitches(first) != _pitches(second):
            pairs.append((first, second))
            at += 1
        at += 1
    return pairs


def _pitches(chord: _Chord) -> set[tuple[str, str]]:
    return {(symbol.pitch, symbol.lift) for symbol in chord}


def _halve(symbol: EncodedSymbol) -> EncodedSymbol:
    kind, value = symbol.rhythm.split("_")
    number = value.rstrip(".")
    result = copy.copy(symbol)
    result.rhythm = f"{kind}_{2 * int(number)}{value[len(number) :]}"
    result._duration = None
    return result
