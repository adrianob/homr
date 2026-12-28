"""
Which end of a slur belongs to which beginning.

The model sees where curves begin and end, one staff at a time. If two overlap, or one
goes from one hand to the other, a beginning can miss its end, and programs draw it on
for lines. So each slur gets a number of its own here, and a beginning or end without
the other is left out, unless that can be on the next page or the one before.
"""

from collections import defaultdict
from dataclasses import dataclass

from homr.music_xml import model as m

# Between the hands and over other slurs, an end more measures later belongs to another one
_FARTHEST = 1
# MusicXML has numbers up to 16
_NUMBERS = 16
_PAGE_BEFORE, _NEXT_PAGE = (-1, 0, 0), (10**6, 0, 0)


@dataclass
class _End:
    note: m.Note
    slur: m.Slur
    measure: int
    at: tuple[int, int, int]  # measure, time in it, place among the notes


def pair_slurs(part: m.Part) -> None:
    ends = [
        _End(note, slur, number, (number, note.start, place))
        for number, measure in enumerate(part.measures)
        for place, note in enumerate(measure.notes())
        for slur in note.slurs
    ]
    ends.sort(key=lambda e: (e.at, e.slur.type == "start"))
    pairs = _pairs(ends)
    paired = {id(e.slur) for pair in pairs for e in pair}
    last = len(part.measures) - 1
    # From where to where a number is taken, with the ends which have it
    taken = [(start.at, stop.at, [start, stop]) for start, stop in pairs]
    for end in ends:
        if id(end.slur) in paired:
            continue
        if end.slur.type == "start" and end.measure == last:
            taken.append((end.at, _NEXT_PAGE, [end]))
        elif end.slur.type == "stop" and end.measure == 0:
            taken.append((_PAGE_BEFORE, end.at, [end]))
        else:
            end.note.slurs = [s for s in end.note.slurs if s is not end.slur]
    # Programs read a measure voice by voice, so a number is free again in the next one
    until: dict[int, tuple[int, int, int]] = {}
    for begins, stops, both in sorted(taken, key=lambda t: t[:2]):
        free = (n for n in range(1, _NUMBERS) if n not in until or until[n][0] < begins[0])
        number = next(free, _NUMBERS)
        until[number] = stops
        for end in both:
            end.slur.number = number


def _pairs(ends: list[_End]) -> list[tuple[_End, _End]]:
    pairs: list[tuple[_End, _End]] = []
    lone: list[_End] = []
    waiting: dict[int, list[_End]] = defaultdict(list)
    for end in ends:
        begun = waiting[end.note.staff]
        if end.slur.type == "start":
            begun.append(end)
            continue
        others = [s for s in begun if s.note is not end.note]
        own = [s for s in others if s.note.voice == end.note.voice] or others
        if own and _can_end(own[-1], end, begun, pairs):
            pairs.append((own[-1], end))
            begun.remove(own[-1])
        else:
            lone.append(end)
    left = sorted((s for begun in waiting.values() for s in begun), key=lambda s: s.at)
    for end in lone:
        across = [
            s
            for s in left
            if s.note.staff != end.note.staff
            and s.at[:2] < end.at[:2]
            and end.measure - s.measure <= _FARTHEST
        ]
        if across:
            pairs.append((across[-1], end))
            left.remove(across[-1])
    return pairs


def _can_end(start: _End, end: _End, begun: list[_End], pairs: list[tuple[_End, _End]]) -> bool:
    """A long slur has no others which began after it on its staff"""
    if end.measure - start.measure <= _FARTHEST:
        return True
    later = any(s.note.staff == end.note.staff and s.at > start.at for s, _ in pairs)
    return start is begun[-1] and not later
