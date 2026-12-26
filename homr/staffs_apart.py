"""
Plain notes over unmarked triplets, e.g. two eighths over three.

The second one of the two eighths is printed so close to a note of the triplet that the
transformer takes both for a chord. If the triplet isn't marked, or was not read as one, nothing
in the measure adds up: the notes of the two staffs are chained to each other in wrong places.

But each staff still makes sense by itself. If one has exactly as many notes as triplets need to
fill the measure, and the notes of the other fill it as they are, then the time of every note is
known without looking at the other staff. What was taken for a chord by mistake shows as notes
with slightly different times, and is put in order.

One note of a triplet can also be lost, as it was printed too close to one of the other staff. A
rest takes its place, so that the notes after it are still in time.
"""

import itertools
from fractions import Fraction

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords
from homr.triplet_restoration import (
    _as_triplet_of,
    _ends_measure,
    _get_length,
    _printed_value,
    estimate_meters,
    _split_into_measures,
)

Chord = list[EncodedSymbol]
# The times of the chords in which a voice has notes, by the index of the chord
Times = dict[int, Fraction]


def time_staffs_apart(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    Takes the symbols of one voice of a page and returns them with the measures put in order in
    which two staffs only make sense by themselves.
    """
    measures = _split_into_measures(symbols)
    meters = estimate_meters(measures, symbols)
    in_measures: list[list[Chord]] = [[]]
    for chord in sort_token_chords(symbols):
        in_measures[-1].append(chord)
        if _ends_measure(chord):
            in_measures.append([])
    is_changed = False
    result: list[Chord] = []
    for chords, measure, meter in zip(in_measures, measures, meters, strict=True):
        in_order = None
        if meter is not None and _get_length(measure) != meter:
            in_order = _put_in_order(chords, meter)
        is_changed |= in_order is not None
        result.extend(chords if in_order is None else in_order)
    return _join(result) if is_changed else symbols


def _join(chords: list[Chord]) -> list[EncodedSymbol]:
    joined: list[EncodedSymbol] = []
    for chord in chords:
        for index, symbol in enumerate(chord):
            if index > 0:
                joined.append(EncodedSymbol("chord"))
            joined.append(symbol)
    return joined


def _is_timed(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith(("note", "rest")) and symbol.get_duration().fraction > 0


def _put_in_order(chords: list[Chord], meter: Fraction) -> list[Chord] | None:
    voices: dict[str, list[int]] = {}
    for index, chord in enumerate(chords):
        for voice in {s.position for s in chord if _is_timed(s)}:
            voices.setdefault(voice, []).append(index)
    for voice, places in voices.items():
        value = _get_only_value(chords, voice, places)
        if value is None:
            continue
        length = Fraction(2, 3 * int(value))
        others = {
            other: _time_by_durations(chords, other, voices[other], meter)
            for other in voices
            if other[:5] != voice[:5]
        }
        known = [times for times in others.values() if times is not None]
        if not known:
            continue
        for lost in _find_lost(len(places), meter / length):
            triplets = {
                place: length * (i + (lost is not None and i >= lost))
                for i, place in enumerate(places)
            }
            if _is_in_order([triplets, *known], len(chords), length / 2):
                rest = None if lost is None else (length * lost, f"rest_{int(value) * 3 // 2}")
                return _split_chords(chords, voice, value, [triplets, *known], rest)
    return None


def _get_only_value(chords: list[Chord], voice: str, places: list[int]) -> str | None:
    """The note value of a voice in which all notes are printed with the same one"""
    values = {
        _printed_value(s) for i in places for s in chords[i] if s.position == voice and _is_timed(s)
    }
    return values.pop() if len(values) == 1 else None


def _time_by_durations(
    chords: list[Chord], voice: str, places: list[int], meter: Fraction
) -> Times | None:
    """When the chords of a voice start if they follow each other, or None if they don't fill
    the measure"""
    clock = Fraction(0)
    times: Times = {}
    for place in places:
        times[place] = clock
        clock += min(
            s.get_duration().fraction for s in chords[place] if s.position == voice and _is_timed(s)
        )
    return times if clock == meter else None


def _find_lost(count: int, needed: Fraction) -> list[int | None]:
    """The places where a note can be lost, the last one first, or None if there are all"""
    if count == needed:
        return [None]
    return list(range(count, 0, -1)) if count == needed - 1 else []


def _is_in_order(voices: list[Times], count: int, tolerance: Fraction) -> bool:
    """
    If what was read as a chord is almost together, but not everywhere, and what was read
    after it isn't before it.
    """
    chords = [[times[i] for times in voices if i in times] for i in range(count)]
    chords = [times for times in chords if times]
    if all(min(times) == max(times) for times in chords):
        return False
    return all(max(times) - min(times) <= tolerance for times in chords) and all(
        max(before) <= min(after) for before, after in itertools.pairwise(chords)
    )


def _split_chords(
    chords: list[Chord],
    voice: str,
    value: str,
    voices: list[Times],
    rest: tuple[Fraction, str] | None,
) -> list[Chord] | None:
    """The chords in the order of their times, and the notes of the voice as triplets"""
    result: list[tuple[Fraction, Chord]] = []
    clock = Fraction(0)
    for index, chord in enumerate(chords):
        if not any(_is_timed(s) for s in chord):
            result.append((clock, chord))
            continue
        parts: dict[Fraction, Chord] = {}
        times = {at[index] for at in voices if index in at}
        for symbol in chord:
            is_triplet = symbol.position == voice and _is_timed(symbol)
            if is_triplet:
                at = voices[0][index]
            elif len(times) == 1:
                at = min(times)
            else:
                own = times - {voices[0].get(index)}
                if len(own) != 1 or symbol.position[:5] == voice[:5]:
                    return None  # another voice, of which it isn't known where it belongs
                at = min(own)
            parts.setdefault(at, []).append(_as_triplet_of(symbol, value) if is_triplet else symbol)
        for at in sorted(parts):
            result.append((at, parts[at]))
        clock = max(parts)
    if rest is not None:
        at, rhythm = rest
        place = next((i for i, (start, _) in enumerate(result) if start >= at), len(result))
        silent = EncodedSymbol(rhythm, position=voice)
        if place < len(result) and result[place][0] == at and _is_timed(result[place][1][0]):
            result[place] = (at, [*result[place][1], silent])
        else:
            result.insert(place, (at, [silent]))
    return [chord for _, chord in result]
