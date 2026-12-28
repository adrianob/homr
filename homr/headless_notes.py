"""
Finds notes of a chord which have no head on the page.

The transformer now and then adds a note to a chord, mostly one on a ledger line that is only
there for the notes beyond it. A line has nothing right above and below it. A head does.
"""

import copy
from collections.abc import Callable, Iterator

import numpy as np

from homr.ledger_lines import _chords, _edge_of_staff, _is_ink, _step, get_staff_space
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

# All in staff spaces. This far above and below the middle of a head there is no line
_BESIDE_THE_LINE = 0.3
# Heads of one chord may stand on both sides of the stem
_REACH = 1.3
# The transformer only knows roughly where it saw a chord
_AROUND = 6
_STRIDE = 0.25
# A stem is thinner, and a head is wider
_STEM = 0.35
_HEAD = 0.6
# With fewer other heads, another note nearby is easily taken for the chord
_MIN_HEADS = 2


def correct_headless_notes(
    gray: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    get_center: Callable[[EncodedSymbol], tuple[float, float] | None],
) -> list[EncodedSymbol]:
    """
    Gives a note without a head to the nearest note of its chord. If another one lasts as
    long, it is left out. get_center tells where a symbol is on the page.

    A head can belong to two voices, such as a half note under the beam of eighths. The
    transformer then writes two notes, and the length of both is needed.
    """
    ink = _is_ink(gray)
    result: list[EncodedSymbol | None] = list(symbols)
    for indices, position, below_top, x in _find_chords(symbols, staff, get_center):
        headless = _find_headless(ink, staff, position, below_top, x)
        if headless is None:
            continue
        index = indices[headless]
        others = [k for k in range(len(indices)) if k != headless]
        if any(symbols[indices[k]].rhythm == symbols[index].rhythm for k in others):
            _leave_out(result, index)
            continue
        near = symbols[indices[min(others, key=lambda k: abs(below_top[k] - below_top[headless]))]]
        moved = copy.copy(symbols[index])
        moved.pitch, moved.lift = near.pitch, near.lift
        result[index] = moved
    return [s for s in result if s is not None]


def _find_chords(
    symbols: list[EncodedSymbol],
    staff: Staff,
    get_center: Callable[[EncodedSymbol], tuple[float, float] | None],
) -> Iterator[tuple[list[int], str, list[int], float]]:
    """The chords of every staff: their notes, the staff, steps below its upper line, and x"""
    for position in ("upper", "lower") if staff.is_grandstaff else ("upper",):
        for indices, clef, _ in _chords(symbols, position):
            top = _edge_of_staff(clef, -1)
            centers = [c for i in indices if (c := get_center(symbols[i])) is not None]
            if len(indices) <= _MIN_HEADS or top is None or not centers:
                continue
            x = float(np.median([c[0] for c in centers]))
            yield indices, position, [top - _step(symbols[i].pitch) for i in indices], x


def _find_headless(
    ink: NDArray, staff: Staff, position: str, below_top: list[int], x: float
) -> int | None:
    """
    Which note has no head where all the others have one. None if there is a place where all
    have one, or if it isn't always the same.
    """
    if len(set(below_top)) <= _MIN_HEADS:
        return None
    unit = get_staff_space(staff)
    places = x + np.arange(-_AROUND, _AROUND + _STRIDE, _STRIDE) * unit
    widths = np.stack([_ink_beside(ink, staff, position, step, places) for step in below_top])
    heads = widths >= _HEAD
    if heads.all(axis=0).any():
        return None
    but_one = (heads.sum(axis=0) == len(below_top) - 1) & (widths.min(axis=0) < _STEM)
    headless = set(widths[:, but_one].argmin(axis=0).tolist())
    return headless.pop() if len(headless) == 1 else None


def _ink_beside(
    ink: NDArray, staff: Staff, position: str, below_top: int, places: NDArray
) -> NDArray:
    """
    How wide the ink is right above or right below a note, whichever is more, if it is at
    each of these places
    """
    unit = get_staff_space(staff)
    first = 5 if staff.is_grandstaff and position == "lower" else 0
    grid = [p.x for p in staff.grid]
    top = np.interp(places, grid, [p.y[first] for p in staff.grid])
    bottom = np.interp(places, grid, [p.y[first + 4] for p in staff.grid])
    y = top + (bottom - top) / 8 * below_top
    height, width = ink.shape
    result = np.zeros(len(places))
    for i, (x, middle) in enumerate(zip(places, y, strict=True)):
        left, right = max(0, round(x - _REACH * unit)), min(width, round(x + _REACH * unit) + 1)
        for side in (-1, 1):
            row = round(middle + side * _BESIDE_THE_LINE * unit)
            if 0 <= row < height and left < right:
                result[i] = max(result[i], ink[row, left:right].sum() / unit)
    return result


def _leave_out(symbols: list[EncodedSymbol | None], index: int) -> None:
    """Together with the sign which joins it to the chord"""
    for beside in (index - 1, index + 1):
        joins = symbols[beside] if 0 <= beside < len(symbols) else None
        if joins is not None and joins.rhythm == "chord":
            symbols[index] = symbols[beside] = None
            return
