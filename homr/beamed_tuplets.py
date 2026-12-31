"""
Tuplets of which the transformer didn't see the number, found by their beams.

The notes of a tuplet mostly stand under one beam, and no others do. In a measure which is
too long, the notes under one or a few beams may be read with the value they are printed
with, e.g. five sixteenths as five fourths of a beat instead of one. Or only some of the notes
under a beam were read as members of the tuplet, or one with a dot was not.

So if a measure doesn't work out, all notes under a beam are tried as one tuplet, for as few
beams as possible. If exactly one way makes the measure as long as its time signature, with
every voice carrying on, then it is read like this.
"""

import copy
import itertools
import re
from collections import defaultdict
from fractions import Fraction

from homr.transformer.vocabulary import BEAMS, EncodedSymbol, kern_to_symbol_duration
from homr.triplet_restoration import (
    Measure,
    _correct_meters,
    _count_breaks,
    _find_meters,
    _get_length,
    _split_into_measures,
    works_out,
)

_VALUE = re.compile(r"(note|rest)_(\d+)(\.*)$")
# More beams than this don't change at once, and more in a measure are not tried
_MAX_CHANGED = 4
_MAX_BEAMS = 10
# The rhythm of every note of a beam which changes
Change = dict[int, str]


def _printed(symbol: EncodedSymbol) -> tuple[str, int, str] | None:
    """If it is a note, the value it is printed with, and its dots"""
    match = _VALUE.match(symbol.rhythm)
    if match is None or int(match[2]) == 0:
        return None
    duration = kern_to_symbol_duration(match[2])
    value = int(match[2]) * duration.normal_notes // duration.actual_notes
    return match[1], value, match[3]


def _find_beams(measure: Measure, symbols: list[EncodedSymbol]) -> list[list[list[int]]]:
    """The chords under each beam of the measure, as the indices of their notes"""
    voices: dict[str, list[list[int]]] = defaultdict(list)
    for chord in measure:
        for voice in sorted({voice for voice, _, _ in chord}):
            voices[voice].append([index for v, _, index in chord if v == voice])
    beams = []
    for chords in voices.values():
        begun: list[list[int]] | None = None
        for chord in chords:
            marks = {part for i in chord for part in symbols[i].slur.split("_") if part in BEAMS}
            if "beamStart" in marks:
                begun = []
            if begun is None:
                continue
            begun.append(chord)
            if "beamStop" in marks:
                beams.append(begun)
                begun = None
    return beams


def _find_changes(beam: list[list[int]], symbols: list[EncodedSymbol]) -> list[Change]:
    """The ways to read the notes under a beam as one tuplet, or as none"""
    printed = {index: _printed(symbols[index]) for chord in beam for index in chord}
    values = [value for value in printed.values() if value is not None]
    if len(values) < len(printed):
        return []
    result = [{i: f"{v[0]}_{v[1]}{v[2]}" for i, v in printed.items() if v is not None}]
    count = len(beam)
    if len({value[1:] for value in values}) == 1 and not values[0][2] and count & (count - 1):
        normal = 1 << (count.bit_length() - 1)
        kern = Fraction(values[0][1] * count, normal)
        if kern.denominator == 1:
            result.append({i: f"{v[0]}_{kern}" for i, v in printed.items() if v is not None})
    first = [printed[chord[0]] for chord in beam]
    length = sum(kern_to_symbol_duration(f"{v[1]}{v[2]}").fraction for v in first if v is not None)
    lasts = length * Fraction(2, 3)
    if len(set(values)) > 1 and lasts.denominator % 3 and lasts.denominator <= 8:  # noqa: PLR2004
        if all(value[1] % 2 == 0 for value in values):
            result.append(
                {i: f"{v[0]}_{v[1] * 3 // 2}{v[2]}" for i, v in printed.items() if v is not None}
            )
    return [c for c in result if any(symbols[i].rhythm != rhythm for i, rhythm in c.items())]


def _with_change(measure: Measure, change: Change) -> Measure:
    durations = {
        i: kern_to_symbol_duration(rhythm.split("_")[1]).fraction for i, rhythm in change.items()
    }
    return [[(v, durations.get(i, d), i) for v, d, i in chord] for chord in measure]


def _find_way(measure: Measure, symbols: list[EncodedSymbol], meter: Fraction) -> Change:
    changes = [_find_changes(beam, symbols) for beam in _find_beams(measure, symbols)]
    changes = [change for change in changes if change]
    if len(changes) > _MAX_BEAMS:
        return {}
    breaks = _count_breaks(measure)[0]
    for count in range(1, min(_MAX_CHANGED, len(changes)) + 1):
        ways = []
        for beams in itertools.combinations(changes, count):
            for parts in itertools.product(*beams):
                change = {i: rhythm for part in parts for i, rhythm in part.items()}
                trial = _with_change(measure, change)
                if works_out(trial, meter) and _count_breaks(trial)[0] <= breaks:
                    ways.append((_count_breaks(trial)[0], change))
        if ways:
            fewest = min(count for count, _ in ways)
            best = [change for count, change in ways if count == fewest]
            return best[0] if len(best) == 1 else {}
    return {}


def restore_beamed_tuplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Takes the symbols of one voice of a page and returns them with these tuplets restored."""
    measures = _split_into_measures(symbols)
    meters = _correct_meters(_find_meters(symbols), [_get_length(m) for m in measures])
    result = list(symbols)
    for measure, meter in zip(measures, meters, strict=True):
        if meter is None or not measure or works_out(measure, meter):
            continue
        for index, rhythm in _find_way(measure, symbols, meter).items():
            result[index] = copy.copy(symbols[index])
            result[index].rhythm = rhythm
            result[index]._duration = None
    return result
