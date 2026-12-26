"""
The tokens of a part as groups of symbols which start together, each with its
start in the measure, and the division and measure lengths found from them.
"""

import math
from collections import Counter, defaultdict
from copy import copy
from fractions import Fraction

import numpy as np

from homr.transformer.vocabulary import EncodedSymbol, sort_token_chords

TimeSignature = tuple[str, str]


def is_timed(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith(("note", "rest"))


def is_grace(symbol: EncodedSymbol) -> bool:
    return "G" in symbol.rhythm


def length(symbol: EncodedSymbol) -> Fraction:
    """In whole notes, 0 for grace notes."""
    return symbol.get_duration().fraction


class SymbolChord:
    def __init__(self, symbols: list[EncodedSymbol], start: Fraction = Fraction(0)) -> None:
        self.symbols = symbols
        self.start = start  # in whole notes from the start of the measure

    def __repr__(self) -> str:
        return str.join("&", [str(s) for s in self.symbols])

    @property
    def rhythm(self) -> str:
        return self.symbols[0].rhythm if self.symbols else ""

    def is_barline(self) -> bool:
        return "barline" in self.rhythm or "repeat" in self.rhythm

    def is_notes(self) -> bool:
        return bool(self.symbols) and is_timed(self.symbols[0]) and not self.is_multi_rest()

    def is_multi_rest(self) -> bool:
        return (
            len(self.symbols) == 1 and self.rhythm.startswith("rest") and self.rhythm.endswith("m")
        )

    def timed(self) -> list[EncodedSymbol]:
        """Notes and rests which take time, grace notes don't."""
        return [s for s in self.symbols if is_timed(s) and length(s) > 0]

    def into_positions(self) -> list["SymbolChord"]:
        buckets: dict[str, list[EncodedSymbol]] = defaultdict(list)
        for symbol in self.symbols:
            buckets[symbol.position].append(symbol)
        chords = [SymbolChord(s, self.start) for s in buckets.values()]
        # Voices of only rests go first
        chords.sort(key=lambda chord: not all(s.rhythm.startswith("rest") for s in chord.symbols))
        return chords


def group_into_chords(voice: list[EncodedSymbol]) -> list[SymbolChord]:
    """Groups with their start times."""
    groups = split_mixed_chords([SymbolChord(s) for s in sort_token_chords(voice)])
    _set_start_times(groups)
    _correct_voices(groups)
    return groups


def _set_start_times(
    groups: list[SymbolChord], join_voices: bool = False, voices_wait: bool = True
) -> None:
    """
    Tokens say which notes start together, not when. A group starts when the earliest
    still-sounding note ends (that is how training data is grouped), but not before the
    earlier notes of its own positions (voices) have ended, unless voices_wait is False.
    """
    time = Fraction(0)
    sounding: list[Fraction] = []
    voice_free: dict[str, Fraction] = {}
    for group in groups:
        if group.is_barline():
            group.start = time
            time, sounding, voice_free = Fraction(0), [], {}
            continue
        if join_voices and group.is_notes():
            group.symbols = _join_free_voice(group.symbols, time, voice_free)
        timed = group.timed() if group.is_notes() else []
        free = max((voice_free.get(s.position, Fraction(0)) for s in timed), default=Fraction(0))
        if voices_wait:
            time = max(time, free)
        sounding = [end for end in sounding if end > time]
        group.start = time
        if not timed:
            continue
        # A position can hold notes of different lengths, the shortest one frees it
        for symbol in sorted(timed, key=length, reverse=True):
            voice_free[symbol.position] = time + length(symbol)
        sounding.extend(time + length(s) for s in timed)
        time = min(sounding)
        sounding = [end for end in sounding if end > time]


_OTHER_VOICE = {"upper": "upper2", "upper2": "upper", "lower": "lower2", "lower2": "lower"}


def _join_free_voice(
    symbols: list[EncodedSymbol], time: Fraction, voice_free: dict[str, Fraction]
) -> list[EncodedSymbol]:
    """
    The model sometimes gives one note of a chord to the other voice of the staff, e.g. the
    top note of a chord under a held melody note. That voice is still sounding, and would
    delay the whole chord. The note belongs to the voice which strikes notes of the same
    length now, if the previous note or rest of that one ends exactly here.
    """
    struck = {
        (s.position, length(s)) for s in symbols if s.rhythm.startswith("note") and length(s) > 0
    }
    result = []
    for symbol in symbols:
        other = _OTHER_VOICE.get(symbol.position)
        if (
            other is not None
            and symbol.rhythm.startswith("note")
            and voice_free.get(symbol.position, Fraction(0)) > time
            and voice_free.get(other) == time
            and (other, length(symbol)) in struck
        ):
            symbol = copy(symbol)  # noqa: PLW2901
            symbol.position = other
        result.append(symbol)
    return result


def _correct_voices(groups: list[SymbolChord]) -> None:
    """
    Corrects the measures which are too long because of the voices of their notes: only where
    the measure gets the length which most measures have. Either single notes were given to the
    wrong voice, or a staff has more than two and lines which sound together share one.
    """
    measures: list[list[SymbolChord]] = [[]]
    for group in groups:
        measures[-1].append(group)
        if group.is_barline():
            measures.append([])
    lengths = Counter(end for end in map(_measure_length, measures) if end > 0)
    if not lengths:
        return
    usual = lengths.most_common(1)[0][0]
    for measure in measures:
        if _measure_length(measure) <= usual:
            continue
        for change in ({"join_voices": True}, {"voices_wait": False}):
            corrected = [SymbolChord(group.symbols) for group in measure]
            _set_start_times(corrected, **change)
            if _measure_length(corrected) == usual:
                for group, other in zip(measure, corrected, strict=True):
                    group.symbols, group.start = other.symbols, other.start
                break


def _measure_length(measure: list[SymbolChord]) -> Fraction:
    return max(
        (g.start + length(s) for g in measure if g.is_notes() for s in g.timed()),
        default=Fraction(0),
    )


_BEFORE_NOTES_ORDER = ["clef", "keySignature", "timeSignature"]


def _split_mixed_chord(symbols: list[EncodedSymbol]) -> list[list[EncodedSymbol]]:
    """
    The transformer sometimes joins a clef, key, time signature or barline to a chord
    of notes, e.g. a clef change in one staff on the beat where the other staff plays.
    Split it: clefs, keys and time signatures go before the notes (in the order they
    have at the start of a line), barlines and repeats after them.
    """
    notes = [s for s in symbols if is_timed(s)]
    if not notes or len(notes) == len(symbols):
        return [symbols]
    others = [s for s in symbols if not is_timed(s)]
    after = [s for s in others if "barline" in s.rhythm or "repeat" in s.rhythm]
    before: dict[str, list[EncodedSymbol]] = defaultdict(list)
    for s in others:
        if s not in after:
            before[s.rhythm.split("_")[0].split("/")[0]].append(s)
    rank = {kind: i for i, kind in enumerate(_BEFORE_NOTES_ORDER)}
    ordered = sorted(before, key=lambda kind: rank.get(kind, len(rank)))
    return [*(before[kind] for kind in ordered), notes, *([s] for s in after)]


def split_mixed_chords(groups: list[SymbolChord]) -> list[SymbolChord]:
    result: list[SymbolChord] = []
    split_barline = False
    for group in groups:
        parts = _split_mixed_chord(group.symbols)
        if split_barline and group.is_barline() and len(parts) == 1:
            # The barline split off the previous chord and this one are the same barline:
            # keep one, preferring a repeat or double barline over a plain barline.
            if group.rhythm == "barline" and result[-1].rhythm != "barline":
                split_barline = False
                continue
            result.pop()
        result.extend(SymbolChord(part) for part in parts)
        split_barline = len(parts) > 1 and result[-1].is_barline()
    return result


def division_and_measure_lengths(
    groups: list[SymbolChord],
) -> tuple[int, list[Fraction], Fraction]:
    """
    The division, one measure length per time signature, estimated from the measures
    up to the next time signature, and the length of the measures before the first time
    signature. Measures before the first one also count towards it.
    """
    lengths = [Fraction(1, 4)] + [length(s) for g in groups if g.is_notes() for s in g.timed()]
    division = math.lcm(*(d.denominator for d in lengths))
    segments: list[list[Fraction]] = [[]]
    leading: list[Fraction] = []
    has_time_signature = False
    end = Fraction(0)
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            if end > 0:
                segments[-1].append(end)
                end = Fraction(0)
            if has_time_signature:
                segments.append([])
            else:
                leading = list(segments[0])
            has_time_signature = True
        elif group.is_barline():
            if end > 0:
                segments[-1].append(end)
            end = Fraction(0)
        elif group.is_notes():
            end = max([end, *(group.start + length(s) for s in group.timed())])
    if end > 0:
        segments[-1].append(end)
    all_measures = [d for segment in segments for d in segment]
    if not all_measures:
        return division, [Fraction(1)] * len(segments), Fraction(1)
    # A time signature without measures after it, e.g. a courtesy one at the end of a
    # system, belongs to the measures of the next one
    result: list[Fraction] = []
    following = Fraction(np.median(all_measures))  # type: ignore[arg-type]
    for segment in reversed(segments):
        if segment:
            following = Fraction(np.median(segment))  # type: ignore[arg-type]
        result.append(following)
    result.reverse()
    leading_length = Fraction(np.median(leading)) if leading else result[0]  # type: ignore[arg-type]
    return division, result, leading_length


def time_signature_of(rhythm: str, measure_length: Fraction) -> tuple[int, int]:
    """
    Beats and beat type of a time signature token, e.g. timeSignature3/4. Without a
    numerator, e.g. timeSignature/4, the beats come from the measure length. If it's no
    whole number of beats, the beat type gets smaller, so that the measures still fit.
    """
    numerator, denominator_text = rhythm.removeprefix("timeSignature").split("/")
    denominator = int(denominator_text)
    if numerator:
        return int(numerator), denominator
    for candidate in (denominator, 2 * denominator, 4 * denominator):
        beats = measure_length * candidate
        if beats.denominator == 1 and candidate <= 16:  # noqa: PLR2004
            return max(int(beats), 1), candidate
    # An unusual length, likely a wrong estimate
    return max(round(measure_length * denominator), 1), denominator


def starts_with_time_signature(groups: list[SymbolChord]) -> bool:
    """Whether a time signature comes before the first note, rest or barline."""
    for group in groups:
        if group.rhythm.startswith("timeSignature"):
            return True
        if group.rhythm.startswith(("note", "rest", "measureRest")) or group.is_barline():
            return False
    return False


def time_signature_length(time: TimeSignature | None) -> Fraction | None:
    if time is None:
        return None
    try:
        result = Fraction(int(time[0]), int(time[1]))
    except (ValueError, ZeroDivisionError):
        return None
    return result if result > 0 else None
