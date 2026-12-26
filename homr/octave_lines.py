"""
Finds octave lines: an "8", "8va" or "8vb" followed by a dotted or dashed line, which moves the
notes it covers by an octave.

The line is found in the picture: a row of small marks at one height with a regular spacing,
which no other notation close to a staff has, except for the dashes after words such as
"cresc.". The figure 8 at its start tells the two apart.

The transformer sees many octave lines too, but often misses their end or reports one
where there is none. So a line in the picture replaces what the transformer reports for
its staff. Where the 8 can't be made out, the transformer reporting a start there will do.
A line over one or two chords can have too few marks to be found, so there the transformer is
believed. Where it reports a longer one without any marks it made it up, e.g. over a high run.
"""

from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from homr.model import MultiStaff, Staff
from homr.simple_logging import eprint
from homr.transformer.vocabulary import OCTAVE_SHIFT_STOP, EncodedSymbol, empty, is_lower_position
from homr.type_definitions import NDArray

# All sizes are in units, the distance between two staff lines
_MAX_MARK_HEIGHT = 0.5
_MAX_MARK_WIDTH = 2.5
_MAX_GAP = 2.5
# A slur or a stem which crosses the line hides some marks
_MAX_HIDDEN = 6
_MAX_SLOPE_STEP = 0.3
_MIN_MARKS = 4
_MIN_MARKS_WITHOUT_FIGURE = 6
# How far the spacing of the marks may be from their median spacing
_SPACING_TOLERANCE = 0.4
# How far from the staff a line may be, and how much closer a staff above the line must
# be than the one below it: a line belongs to the staff below, unless it is an 8vb. High
# notes keep a line far from its own staff, and close to the staff above in a dense page.
_REACH = 10
_PREFER_BELOW = 6
# The figure at the start of the line
_FIGURE_HEIGHT = (0.8, 3.0)
_FIGURE_DISTANCE = 5.0
_HOLES_IN_AN_8 = 2
# How well a figure must match the one of another line of the page, and how far off it may be
_SAME_FIGURE = 0.7
_FIGURE_SLACK = 0.5
# How far left of the first visible mark the transformer may report the start
_HIDDEN_START = 10
# The longest distance between the first and the last note under a line which can be overlooked
_MAX_OVERLOOKED = 10


@dataclass
class OctaveLine:
    start: float
    end: float
    y: float
    has_figure: bool = True


@dataclass
class _Mark:
    left: float
    right: float
    y: float


def _ink(gray: NDArray, unit: float) -> NDArray:
    """Ink as 255. Compares with the paper around it, scans are darker at the edges."""
    block = int(4 * unit) | 1
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 15
    )


def _follow(first: _Mark, marks: list[_Mark], unit: float) -> list[_Mark]:
    """The marks which carry on from the first one to the right with an even spacing."""
    row = [first]
    for mark in marks:
        last = row[-1]
        gap = mark.left - last.right
        if gap <= 0 or abs(mark.y - last.y) > _MAX_SLOPE_STEP * unit:
            continue
        if gap > (_MAX_GAP if len(row) < _MIN_MARKS else _MAX_HIDDEN) * unit:
            break
        if len(row) > 1:
            spacing = float(np.median([b.left - a.left for a, b in zip(row, row[1:], strict=False)]))
            step = mark.left - last.left
            if step < (1 - _SPACING_TOLERANCE) * spacing:
                continue
        row.append(mark)
    return row


def _is_even(row: list[_Mark]) -> bool:
    steps = np.array([b.left - a.left for a, b in zip(row, row[1:], strict=False)])
    return bool(np.mean(np.abs(steps / np.median(steps) - 1) < _SPACING_TOLERANCE) >= 0.75)


def _is_an_8(component: NDArray) -> bool:
    contours, hierarchy = cv2.findContours(component, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return False
    return sum(1 for h in hierarchy[0] if h[3] >= 0) == _HOLES_IN_AN_8


def _looks_like(ink: NDArray, figure: tuple[int, int, int, int], x: int, y: int, unit: float) -> bool:
    """If the figure is at this place too, whatever else runs through it there."""
    left, top, w, h = figure
    pattern = ink[top : top + h, left : left + w]
    slack = max(1, round(_FIGURE_SLACK * unit))
    if x < slack or y < slack:
        return False
    place = ink[y - slack : y + h + slack, x - slack : x + w + slack]
    if place.shape[0] < h or place.shape[1] < w:
        return False
    return float(cv2.matchTemplate(place, pattern, cv2.TM_CCOEFF_NORMED).max()) >= _SAME_FIGURE


def find_octave_lines(gray: NDArray, unit: float) -> list[OctaveLine]:
    """
    The rows of dots or dashes on a page. Those which start with an 8 are octave lines, the
    others can be, e.g. if a slur runs through the 8. If another line of the page has a clear 8,
    it shows what to look for there.
    """
    ink = _ink(gray, unit)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    marks: list[_Mark] = []
    figures: list[tuple[int, int, int, int]] = []
    for label, (x, y, w, h, area) in enumerate(stats):
        if label == 0 or area < 2:  # noqa: PLR2004
            continue
        if h <= max(2, _MAX_MARK_HEIGHT * unit) and w <= _MAX_MARK_WIDTH * unit:
            marks.append(_Mark(x, x + w, y + h / 2))
        elif _FIGURE_HEIGHT[0] * unit <= h <= _FIGURE_HEIGHT[1] * unit and w <= 1.2 * h:
            if _is_an_8(np.pad((labels[y : y + h, x : x + w] == label).astype(np.uint8), 1)):
                figures.append((x, y, w, h))
    marks.sort(key=lambda mark: mark.left)
    lines: list[OctaveLine] = []
    clear: list[tuple[tuple[int, int, int, int], _Mark]] = []
    for x, y, w, h in sorted(figures):
        best: list[_Mark] = []
        for i, mark in enumerate(marks):
            if not 0 < mark.left - (x + w) < _FIGURE_DISTANCE * unit:
                continue
            if not y - 0.3 * h <= mark.y <= y + 1.3 * h:
                continue
            row = _follow(mark, marks[i + 1 :], unit)
            if len(row) >= _MIN_MARKS and _is_even(row) and len(row) > len(best):
                best = row
        if best:
            _add_line(lines, OctaveLine(float(x), best[-1].right, best[0].y, True), unit)
            clear.append(((x, y, w, h), best[0]))
    for i, mark in enumerate(marks):
        row = _follow(mark, marks[i + 1 :], unit)
        if len(row) >= _MIN_MARKS_WITHOUT_FIGURE and _is_even(row):
            start = next(
                (
                    x
                    for figure, first in clear
                    if _looks_like(
                        ink,
                        figure,
                        x := round(mark.left - first.left) + figure[0],
                        round(mark.y - first.y) + figure[1],
                        unit,
                    )
                ),
                None,
            )
            left = mark.left if start is None else float(start)
            _add_line(lines, OctaveLine(left, row[-1].right, mark.y, start is not None), unit)
    return lines


def _add_line(lines: list[OctaveLine], line: OctaveLine, unit: float) -> None:
    if not any(_is_same_line(line, other, unit) for other in lines):
        lines.append(line)


def _is_same_line(a: OctaveLine, b: OctaveLine, unit: float) -> bool:
    return abs(a.y - b.y) < unit and a.start < b.end and b.start < a.end


def _single_staffs(staffs: list[MultiStaff]) -> list[tuple[Staff, str, int]]:
    """Every five lines of the page: their staff, position in it and the index of the top line."""
    result = []
    for row in staffs:
        for staff in row.staffs:
            for top in range(0, len(staff.grid[0].y), 5):
                result.append((staff, "lower" if top else "upper", top))
    return result


def assign_octave_lines(
    gray: NDArray, staffs: list[MultiStaff]
) -> dict[int, list[tuple[OctaveLine, str, str]]]:
    """
    Finds the octave lines of a page. Returns them by the id of their staff, together with
    their position in it (upper or lower) and the token which starts them.
    """
    singles = _single_staffs(staffs)
    if not singles:
        return {}
    unit = float(np.median([np.median(np.diff(p.y[:5])) for s, _, _ in singles for p in s.grid]))
    result: dict[int, list[tuple[OctaveLine, str, str]]] = {}
    for line in find_octave_lines(gray, unit):
        nearest: tuple[float, Staff, str, str] | None = None
        for staff, position, top in singles:
            if line.end < staff.min_x or line.start > staff.max_x:
                continue
            middle = (line.start + line.end) / 2
            point = min(staff.grid, key=lambda p: abs(p.x - middle))
            if len(point.y) < top + 5:
                continue
            above = (point.y[top] - line.y) / unit
            below = (line.y - point.y[top + 4]) / unit
            for distance, extra, token in (
                (above, 0, "octaveShift_8va"),
                (below, _PREFER_BELOW, "octaveShift_8vb"),
            ):
                if 0 < distance < _REACH and (nearest is None or distance + extra < nearest[0]):
                    nearest = (distance + extra, staff, position, token)
        if nearest is None:
            continue
        _, staff, position, token = nearest
        result.setdefault(id(staff), []).append((line, position, token))
    return result


def _is_shift(symbol: EncodedSymbol, position: str) -> bool:
    is_in_position = is_lower_position(symbol.position) == (position == "lower")
    return symbol.rhythm.startswith("octaveShift") and is_in_position


def _confirm(
    symbols: list[EncodedSymbol],
    lines: list[tuple[OctaveLine, str, str]],
    get_x: Callable[[EncodedSymbol], float | None],
    unit: float,
) -> list[tuple[OctaveLine, str, str]]:
    """The lines which start with an 8 or where the transformer reports a start."""
    result = []
    for line, position, token in lines:
        if line.has_figure:
            result.append((line, position, token))
            continue
        for symbol in symbols:
            if symbol.rhythm != token or not _is_shift(symbol, position):
                continue
            x = get_x(symbol)
            if x is not None and -_HIDDEN_START * unit <= x - line.start <= _FIGURE_DISTANCE * unit:
                start = min(line.start, x - unit)
                result.append((OctaveLine(start, line.end, line.y, False), position, token))
                break
    return result


def _is_made_up(
    notes: list[EncodedSymbol],
    position: str,
    lines: list[tuple[OctaveLine, str, str]],
    get_x: Callable[[EncodedSymbol], float | None],
    unit: float,
) -> bool:
    """If no line is along these notes, but should have been found."""
    xs = [
        x
        for note in notes
        if note.rhythm.startswith("note")
        and is_lower_position(note.position) == (position == "lower")
        and (x := get_x(note)) is not None
    ]
    if not xs or max(xs) - min(xs) <= _MAX_OVERLOOKED * unit:
        return False
    return not any(
        line.start < max(xs) and line.end > min(xs) for line, on, _ in lines if on == position
    )


def _drop_wrong_shifts(
    symbols: list[EncodedSymbol],
    positions_with_lines: set[str],
    is_made_up: Callable[[list[EncodedSymbol], str], bool],
) -> list[EncodedSymbol]:
    dropped: set[int] = set()
    for position in ("upper", "lower"):
        shifts = [i for i, symbol in enumerate(symbols) if _is_shift(symbol, position)]
        if position in positions_with_lines:
            dropped.update(shifts)
            continue
        for n, shift in enumerate(shifts):
            if symbols[shift].rhythm == OCTAVE_SHIFT_STOP:
                continue
            end = next(iter(shifts[n + 1 : n + 2]), None)
            if end is None or symbols[end].rhythm != OCTAVE_SHIFT_STOP:
                dropped.add(shift)
            elif is_made_up(symbols[shift:end], position):
                dropped.update((shift, end))
    return [symbol for i, symbol in enumerate(symbols) if i not in dropped]


def add_octave_shifts(
    symbols: list[EncodedSymbol],
    lines: list[tuple[OctaveLine, str, str]],
    get_x: Callable[[EncodedSymbol], float | None],
    unit: float,
) -> list[EncodedSymbol]:
    """
    Adds the tokens of the octave lines around the notes which they cover. Drops the octave
    shifts of the transformer which contradict them, those which never end and long ones where
    there is no line.
    """
    confirmed = _confirm(symbols, lines, get_x, unit)
    symbols = _drop_wrong_shifts(
        symbols,
        {position for _, position, _ in confirmed},
        lambda notes, position: _is_made_up(notes, position, lines, get_x, unit),
    )
    chords: list[list[int]] = []
    for i, symbol in enumerate(symbols):
        if symbol.rhythm == "chord" and chords:
            chords[-1].append(i)
        elif i > 0 and symbols[i - 1].rhythm == "chord" and chords:
            chords[-1].append(i)
        else:
            chords.append([i])
    before: dict[int, list[EncodedSymbol]] = {}
    for line, position, token in confirmed:
        covered = []
        for place, chord in enumerate(chords):
            xs = [
                x
                for i in chord
                if symbols[i].rhythm.startswith("note")
                and is_lower_position(symbols[i].position) == (position == "lower")
                and (x := get_x(symbols[i])) is not None
            ]
            if xs and line.start - 0.5 * unit <= np.median(xs) <= line.end + 0.5 * unit:
                covered.append(place)
        if not covered:
            continue
        for place, rhythm in ((covered[0], token), (covered[-1] + 1, OCTAVE_SHIFT_STOP)):
            shift = EncodedSymbol(rhythm, empty, empty, empty, empty, position)
            before.setdefault(place, []).append(shift)
    result: list[EncodedSymbol] = []
    for place, chord in enumerate(chords):
        result.extend(before.get(place, []))
        result.extend(symbols[i] for i in chord)
    result.extend(before.get(len(chords), []))
    return result
