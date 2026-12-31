"""
Ties of which the transformer sees one end only, or nothing.

It tells for each note if a curve begins or ends there. Where several ties are close to each
other, as in chords, or at notes with two stems, it often leaves some out. But a tie is easy
to find once it's known where to look: it goes from a note to the next one of the same
name, in a flat and thin bow above or below both.

At the end of a line it goes on to the end of the staff, and into the first note of the next
line from as far before it as there is room.

If the first note lasts until the second one starts is known later, see passes.convert_ties.
"""

import copy
from collections.abc import Callable
from itertools import count

import numpy as np

from homr.double_signs import find_height
from homr.ledger_lines import PITCH, get_staff_space, is_ink
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote
from homr.type_definitions import NDArray

# All sizes are in staff spaces. How far from the middle of the heads the ends of a tie are,
# to the side and up or down, and how much higher its middle is.
_INSET = np.arange(0.2, 1.5, 0.2)
_OFF = np.arange(0.2, 1.25, 0.1)
_BOW = np.arange(0.25, 1.75, 0.1)
_SHORTEST = 0.8
# Beams are thicker, stems and heads are higher
_THICK = 0.42
_POINTS = 32
# So much of a bow must be there if the transformer saw one end of it, or none
_ONE_END, _NO_END = 0.7, 0.88

# Over the end of a line both halves must be there. The second one is this long.
_HALF = 0.8
_LENGTHS = np.arange(1.5, 5.1, 0.5)
_OVER_THE_END = 0

Point = tuple[float, float]
_tie_numbers = count(1)


def _keep_thin(ink: NDArray, unit: float) -> NDArray:
    """The ink which isn't in vertical runs higher than a curve is thick"""
    padded = np.pad(ink.astype(np.int8), ((1, 1), (0, 0))).T
    steps = np.diff(padded, axis=1)
    columns, starts = np.nonzero(steps == 1)
    _, ends = np.nonzero(steps == -1)
    fits = ends - starts <= max(2, _THICK * unit)
    result = np.zeros_like(padded, dtype=np.int8)
    np.add.at(result, (columns[fits], starts[fits]), 1)
    np.add.at(result, (columns[fits], ends[fits]), -1)
    return (np.cumsum(result, axis=1)[:, :-2] > 0).T


def measure_bow(thin: NDArray, start: Point, end: Point, unit: float) -> float:
    """How much of the best bow between the middles of two heads is there, 1 is all of it"""
    t = np.linspace(0, 1, _POINTS)
    height, width = thin.shape
    best = 0.0
    for before in _INSET:
        for after in _INSET:
            x1, x2 = start[0] + before * unit, end[0] - after * unit
            if x2 - x1 < _SHORTEST * unit:
                continue
            xs = x1 + (x2 - x1) * t
            base = np.interp(xs, (start[0], end[0]), (start[1], end[1]))
            bows = unit * (_OFF[:, None, None] + _BOW[None, :, None] * 4 * t * (1 - t))
            columns = np.clip(np.round(xs).astype(int), 0, width - 1)
            for ys in (base - bows, base + bows):
                rows = np.clip(np.round(ys).astype(int), 0, height - 1)
                best = max(best, float(thin[rows, columns].mean(axis=-1).max()))
    return best


def _with(symbol: EncodedSymbol, name: str, number: int) -> EncodedSymbol:
    result = copy.copy(symbol)
    setattr(result, name, number)
    return result


def find_ties(
    image: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    get_center: Callable[[EncodedSymbol], Point | None],
) -> list[EncodedSymbol]:
    """Numbers the ends of the ties which are on the page, get_center tells where a symbol is."""
    unit = get_staff_space(staff)
    gray = image if image.ndim == 2 else image.min(axis=2)  # noqa: PLR2004
    thin = _keep_thin(is_ink(gray), unit)
    clefs: dict[str, str] = {}
    last: dict[tuple[str, str], tuple[int, Point, int]] = {}
    notes = [i for i, s in enumerate(symbols) if s.rhythm.startswith("note")]
    ends_measure = ["barline" in s.rhythm or "repeat" in s.rhythm for s in symbols]
    first_measure = sum(ends_measure[: notes[0]]) if notes else 0
    last_measure = sum(ends_measure[: notes[-1]]) if notes else 0
    measure = 0
    result = list(symbols)
    for index, symbol in enumerate(symbols):
        rhythm = symbol.rhythm
        if rhythm.startswith("clef"):
            is_for_both = symbol.position in (nonote, empty)
            for position in ("upper", "lower") if is_for_both else (symbol.position,):
                clefs[position] = rhythm
        elif ends_measure[index]:
            measure += 1
        elif rhythm.startswith("note") and "G" not in rhythm and PITCH.match(symbol.pitch):
            position = symbol.position.rstrip("2")
            center = get_center(symbol)
            if center is None:
                continue
            y = find_height(staff, position, clefs.get(position, ""), symbol.pitch, center[0])
            if y is None:
                continue
            here = center[0], y
            before = last.get((position, symbol.pitch))
            if before is not None and here[0] - before[1][0] < unit:
                continue  # two voices share the head
            last[position, symbol.pitch] = index, here, measure
            if before is None and measure == first_measure:
                begins = ((here[0] - length * unit, y) for length in _LENGTHS)
                if any(measure_bow(thin, begin, here, unit) >= _HALF for begin in begins):
                    result[index] = _with(symbol, "tie_stop", _OVER_THE_END)
            if before is None or measure - before[2] > 1:
                continue
            ends = ("slurStart" in symbols[before[0]].slur) + ("slurStop" in symbol.slur)
            if ends == 2:  # noqa: PLR2004
                continue
            if measure_bow(thin, before[1], here, unit) >= (_ONE_END if ends else _NO_END):
                number = next(_tie_numbers)
                result[before[0]] = _with(result[before[0]], "tie_start", number)
                result[index] = _with(result[index], "tie_stop", number)
    edge = staff.grid[-1].x + unit
    for index, here, in_measure in last.values():
        if in_measure == last_measure:
            if measure_bow(thin, here, (edge, here[1]), unit) >= _HALF:
                result[index] = _with(result[index], "tie_start", _OVER_THE_END)
    return result
