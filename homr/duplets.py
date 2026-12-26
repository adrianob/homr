"""
Finds duplets: two eighths in the time of three, as in many pieces in 9/8.

The transformer has no symbol for them and reads two plain eighths. The voice is then too
short for its measure, by an eighth for every duplet. Where taking pairs of eighths as duplets
fills the measure exactly, they become dotted eighths, which last just as long. So do quarters
beside them if the voices only then meet.
"""

import copy
import re
from collections import Counter
from fractions import Fraction

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords
from homr.triplet_restoration import works_out

_BEAT = Fraction(3, 8)
_COMPOUND = re.compile(r"timeSignature(6|9|12|15)/8$")
_METER = re.compile(r"timeSignature\d+/\d+$")
_VOICES = ("upper", "upper2", "lower", "lower2")

# Without a time signature 3/4 and 6/8 look the same, so only these lengths tell a compound meter
_ONLY_COMPOUND = (Fraction(9, 8), Fraction(15, 8))

# The notes or rests of a voice which start together
_Chord = list[EncodedSymbol]


def restore_duplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Takes the symbols of one voice of a page and returns them with the duplets restored."""
    measures: list[tuple[list[list[EncodedSymbol]], str | None]] = [([], None)]
    signature = None
    for chord in sort_token_chords(symbols):
        rhythm = chord[0].rhythm
        if _METER.match(rhythm):
            signature = rhythm
            measures[-1] = (measures[-1][0], signature)
        elif "barline" in rhythm or "repeat" in rhythm:
            measures.append(([], signature))
        elif rhythm.startswith(("note", "rest")):
            measures[-1][0].append(chord)

    usual = _usual_length([measure for measure, _ in measures])
    dotted: set[int] = set()
    for measure, signature in measures:
        meter = usual if signature is None else _compound_length(signature)
        if meter is None:
            continue
        in_measure = {id(s) for chord in _find_in_measure(measure, meter) for s in chord}
        dotted |= in_measure | _find_quarters_beside(measure, meter, in_measure)
    return [_dot(symbol) if id(symbol) in dotted else symbol for symbol in symbols]


def _find_in_measure(measure: list[list[EncodedSymbol]], meter: Fraction) -> list[_Chord]:
    voices = {voice: _get_voice(measure, voice) for voice in _VOICES}
    found = [chord for voice in voices.values() for chord in _find_duplets(voice, meter)]
    members = {id(symbol) for chord in found for symbol in chord}
    # A voice which lost notes to another voice, or got some, can't show its duplets by its length
    for chords in voices.values():
        fits = sum(map(_length, chords), Fraction(0)) == meter
        if fits or any(id(symbol) in members for chord in chords for symbol in chord):
            continue
        for group in _group_by_beam(chords):
            beside = [
                any(id(other) in members for other in together)
                for chord in group
                for together in measure
                if any(symbol is chord[0] for symbol in together)
            ]
            if all(beside) and all(map(_is_eighth, group)):
                found.extend(group)
        found.extend(_find_rests_beside(measure, chords, members))
    return found


def _adds_up(measure: list[_Chord], meter: Fraction, dotted: set[int]) -> bool:
    """If the measure has the right length, with something starting wherever a note ends."""
    return works_out(
        [
            [
                (s.position, _length([_dot(s) if id(s) in dotted else s]), i)
                for i, s in enumerate(chord)
                if _length([s]) > 0
            ]
            for chord in measure
        ],
        meter,
    )


def _find_quarters_beside(
    measure: list[_Chord], meter: Fraction, members: set[int]
) -> set[int]:
    """The quarters which start with a note of a duplet, if the measure only adds up with them."""
    quarters = {
        id(symbol)
        for chord in measure
        if any(id(symbol) in members for symbol in chord)
        for symbol in chord
        if symbol.rhythm == "note_4"
    }
    if not quarters or _adds_up(measure, meter, members):
        return set()
    return quarters if _adds_up(measure, meter, members | quarters) else set()


def _find_rests_beside(
    measure: list[list[EncodedSymbol]], voice: list[_Chord], members: set[int]
) -> list[_Chord]:
    """The eighth rests of a voice which start together with the rest of a duplet."""
    in_voice = {id(symbol) for chord in voice for symbol in chord}
    return [
        [symbol]
        for together in measure
        if any(id(other) in members and other.rhythm == "rest_8" for other in together)
        for symbol in together
        if symbol.rhythm == "rest_8" and id(symbol) in in_voice
    ]


def _compound_length(signature: str) -> Fraction | None:
    match = _COMPOUND.match(signature)
    return Fraction(int(match[1]), 8) if match else None


def _dot(symbol: EncodedSymbol) -> EncodedSymbol:
    result = copy.copy(symbol)
    result.rhythm += "."
    result._duration = None
    return result


def _get_voice(measure: list[list[EncodedSymbol]], voice: str) -> list[_Chord]:
    chords = [
        [
            s
            for s in chord
            if s.position == voice and s.rhythm.startswith(("note", "rest")) and _length([s]) > 0
        ]
        for chord in measure
    ]
    return [chord for chord in chords if chord]


def _length(chord: _Chord) -> Fraction:
    # a measure rest has no length of its own
    if chord[0].rhythm.endswith("m") or "_" not in chord[0].rhythm:
        return Fraction(0)
    return chord[0].get_duration().fraction


def _usual_length(measures: list[list[list[EncodedSymbol]]]) -> Fraction | None:
    """The length most measures have, if it can only be that of a compound meter."""
    lengths = Counter(
        max(sum(map(_length, _get_voice(measure, voice)), Fraction(0)) for voice in _VOICES)
        for measure in measures
        if measure
    )
    if not lengths:
        return None
    length, count = lengths.most_common(1)[0]
    return length if length in _ONLY_COMPOUND and 2 * count > lengths.total() else None


def _group_by_beam(voice: list[_Chord]) -> list[list[_Chord]]:
    """The chords under each beam. Notes and rests without a beam are on their own."""
    groups: list[list[_Chord]] = []
    is_open = False
    for chord in voice:
        beams = " ".join(symbol.slur for symbol in chord)
        if is_open:
            groups[-1].append(chord)
        else:
            groups.append([chord])
        is_open = "beamStart" in beams or (is_open and "beamStop" not in beams)
    return groups


def _is_eighth(chord: _Chord) -> bool:
    return all(symbol.rhythm in ("note_8", "rest_8") for symbol in chord)


def _is_single(group: list[_Chord]) -> bool:
    return len(group) == 1 and not any("beam" in symbol.slur for symbol in group[0])


def _can_join(chord: _Chord, group: list[_Chord]) -> bool:
    """A beam starts with its first note, so only a rest can come before a whole one."""
    return _is_single(group) or (chord[0].rhythm.startswith("rest") and len(group) > 1)


def _find_duplets(voice: list[_Chord], meter: Fraction) -> list[_Chord]:
    """
    The chords which belong to duplets, if the voice then fills the measure. A duplet starts
    on a beat, and all notes under a beam are in duplets or none.
    """
    if any(len({symbol.rhythm for symbol in chord}) > 1 for chord in voice):
        return []
    missing = meter - sum(map(_length, voice), Fraction(0))
    if missing <= 0 or missing.denominator > 8:  # noqa: PLR2004
        return []
    groups = _group_by_beam(voice)

    def search(at: int, clock: Fraction) -> list[_Chord] | None:
        if at == len(groups):
            return [] if clock == meter else None
        if clock > meter:
            return None
        group = groups[at]
        pair, after = group, at + 1
        if after < len(groups) and _is_single(group) and _can_join(group[0], groups[after]):
            pair, after = group + groups[after], after + 1
        if (
            (clock / _BEAT).denominator == 1
            and len(pair) % 2 == 0
            and all(map(_is_eighth, pair))
            and any(symbol.rhythm.startswith("note") for chord in pair for symbol in chord)
        ):
            rest = search(after, clock + len(pair) * _BEAT / 2)
            if rest is not None:
                return pair + rest
        rest = search(at + 1, clock + sum(map(_length, group), Fraction(0)))
        return rest

    return search(0, Fraction(0)) or []
