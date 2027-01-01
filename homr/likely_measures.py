"""
Measures which don't add up, read as the transformer almost did.

The transformer decides on one symbol after the other and never comes back to one. Where it
wasn't sure, the next best choice is often the right one, and only the end of the measure tells:
the notes then take as long as the time signature says. So for every measure of another length,
the likeliest reading which has the right one is looked for. It can take the other choices for
the values of notes and rests, and join two chords or part one where the transformer hesitated.
The notes of a chord change together, and so do those of a tuplet, one after the other.
"""

import copy
import heapq
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from fractions import Fraction

from homr.music_xml.tokens import (
    SymbolChord,
    _measure_length,
    _set_start_times,
)
from homr.transformer.vocabulary import (
    EncodedSymbol,
    kern_to_symbol_duration,
)
from homr.triplet_restoration import (
    _correct_meters,
    _find_meters,
    _get_length,
    _split_into_measures,
)

# A choice is at most so much less likely than the one which was made, in logarithms.
# What is less likely still was never considered: the transformer gives every symbol a little.
_MAX_COST = 6.0
# No change is for free, even if it was about as likely
_LEAST_COST = 0.05
# A reading which costs more altogether isn't taken
_MAX_TOTAL = 6.0
# The next best reading, with other times, must cost so much more
_MIN_LEAD = 0.5
# The notes of a tuplet follow the first one, as the transformer decides on them knowing that one
_SAME_AGAIN = 0.3
# What is unlikely in music: a voice which begins while it still sounds, or stops without a rest
_OVERLAP = 2.0
_GAP = 1.0
_SECOND_GAP = 0.2
# Readings which are followed at the same time
_WIDTH = 400
_WAYS = 24
_GIVE_UP = 12.0
# Longer measures take too long, they are mostly several which were read as one
_MAX_GROUPS = 80

# When each voice ends
Ends = tuple[tuple[str, Fraction], ...]


@dataclass(frozen=True)
class State:
    """Where the music is after some chords. What follows only depends on this."""

    time: Fraction = Fraction(0)
    sounding: tuple[Fraction, ...] = ()
    free: Ends = ()
    # By voice, which value the last note was read as and which one it was given
    changes: tuple[tuple[str, tuple[str, str]], ...] = ()


@dataclass(frozen=True)
class Reading:
    """What was changed for it, by the index of the symbols, and when its chords begin"""

    cost: float = 0.0
    rhythms: tuple[tuple[int, str], ...] = ()
    parted: tuple[int, ...] = ()
    joined: tuple[int, ...] = ()
    times: tuple[Fraction, ...] = ()


@dataclass(frozen=True)
class _Way:
    """One of the values which notes can have"""

    cost: float = 0.0
    rhythms: tuple[tuple[int, str], ...] = ()
    change: tuple[str, str] | None = None


Layer = dict[State, Reading]

_DURATIONS: dict[str, Fraction] = {}


def _duration(rhythm: str) -> Fraction:
    if rhythm not in _DURATIONS:
        _DURATIONS[rhythm] = kern_to_symbol_duration(rhythm.split("_")[1]).fraction
    return _DURATIONS[rhythm]


def _is_timed(rhythm: str) -> bool:
    return rhythm.startswith(("note", "rest")) and "G" not in rhythm and not rhythm.endswith("m")


def _choices(symbol: EncodedSymbol) -> dict[str, float]:
    """What else the symbol could be, and how much less likely that is"""
    options = symbol.options
    if not options:
        return {}
    best = options[0][0][1]
    return {rhythm: best - p for rhythm, p in options[0] if best - p <= _MAX_COST}


def _other_values(symbol: EncodedSymbol) -> dict[str, float]:
    kind = symbol.rhythm.split("_")[0]
    return {
        rhythm: max(cost, _LEAST_COST)
        for rhythm, cost in _choices(symbol).items()
        if rhythm != symbol.rhythm
        and rhythm.startswith(kind)
        and _is_timed(rhythm)
        and _duration(rhythm) > 0
    }


def _ways_of_voice(
    symbols: list[EncodedSymbol], indices: list[int], before: tuple[str, str] | None
) -> list[_Way]:
    """The values which the notes of a voice in a chord can have, after this change of the last"""
    first = symbols[indices[0]].rhythm
    alike = [i for i in indices if symbols[i].rhythm == first]
    together = _other_values(symbols[alike[0]])
    if before is not None and before[0] == first:
        together[before[1]] = min(_SAME_AGAIN, together.get(before[1], _SAME_AGAIN))
    ways = [_Way()]
    for rhythm, cost in together.items():
        ways.append(_Way(cost, tuple((i, rhythm) for i in alike), (first, rhythm)))
    for i in indices:
        if i != alike[0]:
            for rhythm, cost in _other_values(symbols[i]).items():
                ways.append(_Way(cost, ((i, rhythm),)))
    return ways


def _play(
    state: State, voices: dict[str, list[int]], rhythms: dict[int, str]
) -> tuple[float, Fraction, State]:
    """Times a chord as homr.music_xml.tokens does: how odd it is, when it begins, what is next"""
    free = dict(state.free)
    start = max([state.time, *(free.get(voice, Fraction(0)) for voice in voices)])
    cost = _OVERLAP if start > state.time else 0.0
    cost += sum(_gap(voice) for voice in voices if free.get(voice, start) < start)
    ends = [end for end in state.sounding if end > start]
    for voice, indices in voices.items():
        lengths = [_duration(rhythms[i]) for i in indices]
        ends.extend(start + length for length in lengths)
        free[voice] = start + min(lengths)
    time = min(ends)
    sounding = tuple(sorted({end for end in ends if end > time}))
    return cost, start, State(time, sounding, tuple(sorted(free.items())), state.changes)


def _gap(voice: str) -> float:
    return _SECOND_GAP if voice.endswith("2") else _GAP


class _Search:
    """
    The likeliest readings of a measure which fill it, with different times. Groups are the
    notes and rests which were read as starting together.
    """

    def __init__(
        self, symbols: list[EncodedSymbol], groups: list[list[int]], meter: Fraction
    ) -> None:
        self.symbols = symbols
        self.groups = groups
        self.meter = meter

    def run(self) -> list[Reading]:
        layers: list[Layer] = [{} for _ in range(len(self.groups) + 1)]
        layers[0][State()] = Reading()
        for k, group in enumerate(self.groups):
            parts = [(n, _cost_to_part(self.symbols, group[n])) for n in range(1, len(group))]
            following = self.groups[k + 1] if k + 1 < len(self.groups) else []
            to_join = _choices(self.symbols[following[0]]).get("chord") if following else None
            for state, reading in heapq.nsmallest(
                _WIDTH, layers[k].items(), key=lambda item: item[1].cost
            ):
                self._add(layers[k + 1], state, reading, group)
                if to_join is not None:
                    joined = replace(
                        reading,
                        cost=reading.cost + max(to_join, _LEAST_COST),
                        joined=(*reading.joined, following[0]),
                    )
                    self._add(layers[k + 2], state, joined, group + following)
                for n, to_part in parts:
                    if to_part is None:
                        continue
                    parted = replace(
                        reading, cost=reading.cost + to_part, parted=(*reading.parted, group[n])
                    )
                    middle: Layer = {}
                    self._add(middle, state, parted, group[:n])
                    for other, first in middle.items():
                        self._add(layers[k + 1], other, first, group[n:])
        found = [
            replace(reading, cost=reading.cost + self._cost_of_end(state))
            for state, reading in layers[-1].items()
            if max([state.time, *state.sounding]) == self.meter
        ]
        return sorted(found, key=lambda reading: reading.cost)

    def _cost_of_end(self, state: State) -> float:
        ends = {self.meter, *state.sounding}
        return sum(_gap(voice) for voice, end in state.free if end not in ends)

    def _add(self, layer: Layer, state: State, reading: Reading, indices: list[int]) -> None:
        """Adds the ways to read a chord after this state"""
        voices: dict[str, list[int]] = defaultdict(list)
        for i in indices:
            voices[self.symbols[i].position].append(i)
        last = dict(state.changes)
        ways: list[tuple[float, tuple[tuple[int, str], ...], dict[str, tuple[str, str] | None]]]
        ways = [(0.0, (), {})]
        for voice, own in voices.items():
            ways = heapq.nsmallest(
                _WAYS,
                [
                    (cost + way.cost, rhythms + way.rhythms, {**changes, voice: way.change})
                    for cost, rhythms, changes in ways
                    for way in _ways_of_voice(self.symbols, own, last.get(voice))
                ],
                key=lambda way: way[0],
            )
        for cost, rhythms, changes in ways:
            values = {i: self.symbols[i].rhythm for i in indices} | dict(rhythms)
            oddness, start, after = _play(state, voices, values)
            total = reading.cost + cost + oddness
            if total > _GIVE_UP or max([after.time, *after.sounding]) > self.meter:
                continue
            now = {**last, **changes}
            kept = tuple(sorted((voice, change) for voice, change in now.items() if change))
            key = replace(after, changes=kept)
            if key not in layer or total < layer[key].cost:
                layer[key] = replace(
                    reading,
                    cost=total,
                    rhythms=reading.rhythms + rhythms,
                    times=(*reading.times, start),
                )


def _cost_to_part(symbols: list[EncodedSymbol], index: int) -> float | None:
    """How unlikely it is that the chord ended before this note, None if the transformer was sure"""
    token = symbols[index - 1]
    if token.rhythm != "chord":
        return None
    costs = [c for rhythm, c in _choices(token).items() if _is_timed(rhythm)]
    return max(min(costs), _LEAST_COST) if costs else None


def _groups(symbols: list[EncodedSymbol]) -> list[list[list[int]]]:
    """For every measure the indices of the notes and rests of each chord"""
    measures: list[list[list[int]]] = [[]]
    in_chord = False
    chord: list[int] = []

    def close() -> None:
        nonlocal chord
        if chord:
            kinds = [symbols[i].rhythm for i in chord]
            timed = [
                i
                for i in chord
                if _is_timed(symbols[i].rhythm) and _duration(symbols[i].rhythm) > 0
            ]
            if timed:
                measures[-1].append(timed)
            if "barline" in kinds[0] or "repeat" in kinds[0]:
                measures.append([])
        chord = []

    for i, symbol in enumerate(symbols):
        if symbol.rhythm == "chord":
            in_chord = True
        elif in_chord and chord:
            chord.append(i)
            in_chord = False
        else:
            close()
            chord = [i]
            in_chord = False
    close()
    return measures


def restore_likely_measures(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Takes the symbols of one voice of a page and returns them with these measures corrected."""
    measures = _split_into_measures(symbols)
    meters = _correct_meters(_find_meters(symbols), [_get_length(m) for m in measures])
    groups = _groups(symbols)
    if len(groups) != len(measures):
        return symbols
    rhythms: dict[int, str] = {}
    parted: set[int] = set()
    joined: set[int] = set()
    for group, meter in zip(groups, meters, strict=True):
        if meter is None or not group or len(group) > _MAX_GROUPS:
            continue
        if _length_of(symbols, group) == meter:
            continue
        found = _Search(symbols, group, meter).run()
        if not found:
            continue
        best = found[0]
        rival = next((r.cost for r in found[1:] if r.times != best.times), math.inf)
        if best.cost > _MAX_TOTAL or rival - best.cost < _MIN_LEAD:
            continue
        rhythms.update(best.rhythms)
        parted.update(best.parted)
        joined.update(best.joined)
    return _apply(symbols, rhythms, parted, joined)


def _length_of(symbols: list[EncodedSymbol], group: list[list[int]]) -> Fraction:
    chords = [SymbolChord([symbols[i] for i in chord]) for chord in group]
    _set_start_times(chords)
    return _measure_length(chords)


def _apply(
    symbols: list[EncodedSymbol], rhythms: dict[int, str], parted: set[int], joined: set[int]
) -> list[EncodedSymbol]:
    result: list[EncodedSymbol] = []
    for i, symbol in enumerate(symbols):
        if i in joined:
            result.append(EncodedSymbol("chord"))
        if i in parted and result and result[-1].rhythm == "chord":
            result.pop()
        if i in rhythms:
            symbol = copy.copy(symbol)  # noqa: PLW2901
            symbol.rhythm = rhythms[i]
            symbol._duration = None
        result.append(symbol)
    return result
