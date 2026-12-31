"""
Double sharps and double flats which the transformer takes for no sign at all.

It then calls the note plain. But a plain note where the key signature or an earlier sign of the
measure has a sharp or flat needs a natural, and that is printed. If something else stands at its
place, it tells which sign it is: a double sharp is as small as a note head, a double flat is as
tall as a natural but more than twice as wide.
"""

import copy
from collections.abc import Callable
from dataclasses import dataclass

import cv2
import numpy as np

from homr.circle_of_fifths import key_signature_alters
from homr.ledger_lines import PITCH, _edge_of_staff, _step, get_staff_space
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote
from homr.type_definitions import NDArray

_BY_KEY = {-1: "b", 0: empty, 1: "#"}
# All sizes are in staff spaces. A sign stands so far before its note at most, as those of a chord
# stand next to each other, and its middle so far above or below it. That of a flat is higher.
_BEFORE = 4.5
_OFF = 0.4
_FLAT_ABOVE = 1.0
# Naturals and flats, naturals and single flats, double flats, double sharps
_TALL = 1.8
_NARROW = 1.2
_WIDE = 1.3, 2.4
# Signs of a chord which touch each other are higher
_HIGH = 3.0
_SMALL = 0.75, 1.4
# Pieces this near to each other belong to one sign, and a piece with less ink is none
_GAP = 0.4
_SPECK = 0.02


@dataclass(frozen=True)
class Sign:
    """A piece of the mask of signs, in staff spaces. x and y are from the note to its middle."""

    x: float
    y: float
    width: float
    height: float


def _find_signs(signs: NDArray, x: float, y: float, unit: float, gap: float = 0.0) -> list[Sign]:
    """What stands before a note, the nearest first. Pieces so near to each other are joined."""
    left, right = max(0, int(x - (_BEFORE + 1) * unit)), max(0, int(x + 0.3 * unit))
    top, bottom = max(0, int(y - 3 * unit)), max(0, int(y + 3 * unit))
    window = (signs[top:bottom, left:right] > 0).astype(np.uint8)
    if window.size == 0 or not window.any():
        return []
    size = 2 * round(gap * unit / 2) + 1
    joined = cv2.morphologyEx(window, cv2.MORPH_CLOSE, np.ones((size, size), np.uint8))
    count, labels = cv2.connectedComponents(joined, connectivity=8)
    found = []
    for i in range(1, count):
        rows, columns = np.nonzero((labels == i) & (window > 0))
        if len(rows) < _SPECK * unit**2:
            continue
        x_min, x_max, y_min, y_max = columns.min(), columns.max() + 1, rows.min(), rows.max() + 1
        found.append(
            Sign(
                (left + (x_min + x_max) / 2 - x) / unit,
                (top + (y_min + y_max) / 2 - y) / unit,
                (x_max - x_min) / unit,
                (y_max - y_min) / unit,
            )
        )
    return sorted((sign for sign in found if -_BEFORE <= sign.x), key=lambda sign: -sign.x)


def _read_sign(signs: NDArray, x: float, y: float, unit: float, expected: str) -> str | None:
    """
    The lift of a note which was read as plain where a sharp or flat is expected. None if
    nothing there tells it. Thin signs fall into pieces, but signs next to each other must
    not be joined if one of them is whole.
    """
    for sign in _find_signs(signs, x, y, unit) + _find_signs(signs, x, y, unit, _GAP):
        if abs(sign.y) <= _OFF and sign.height >= _TALL and sign.width <= _NARROW:
            return empty
        is_small = all(_SMALL[0] <= size <= _SMALL[1] for size in (sign.width, sign.height))
        if expected[0] == "#" and abs(sign.y) <= _OFF and is_small:
            return "##"
        is_two_flats = _TALL <= sign.height <= _HIGH and _WIDE[0] <= sign.width <= _WIDE[1]
        if expected[0] == "b" and -_FLAT_ABOVE <= sign.y <= 0 and is_two_flats:
            return "bb"
    return None


def find_height(staff: Staff, position: str, clef: str, pitch: str, x: float) -> float | None:
    """Where a note of this name is printed"""
    lowest = _edge_of_staff(clef, 1)
    if lowest is None:
        return None
    first = 5 if staff.is_grandstaff and position == "lower" else 0
    xs = [p.x for p in staff.grid]
    top = float(np.interp(x, xs, [p.y[first] for p in staff.grid]))
    bottom = float(np.interp(x, xs, [p.y[first + 4] for p in staff.grid]))
    return bottom - (_step(pitch) - lowest) * (bottom - top) / 8


def restore_double_signs(
    signs: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    get_center: Callable[[EncodedSymbol], tuple[float, float] | None],
) -> list[EncodedSymbol]:
    """signs is the mask of all signs on the page, get_center tells where a symbol is on it."""
    unit = get_staff_space(staff)
    clefs: dict[str, str] = {}
    key = key_signature_alters(0)
    altered: dict[tuple[str, str], str] = {}
    result = []
    for symbol in symbols:
        rhythm = symbol.rhythm
        if rhythm.startswith("clef"):
            is_for_both = symbol.position in (nonote, empty)
            for position in ("upper", "lower") if is_for_both else (symbol.position,):
                clefs[position] = rhythm
        elif rhythm.startswith("keySignature"):
            key = key_signature_alters(int(rhythm.split("_")[1]))
            altered = {}
        elif "barline" in rhythm or "repeat" in rhythm:
            altered = {}
        elif rhythm.startswith("note") and PITCH.match(symbol.pitch):
            place = symbol.position, symbol.pitch
            expected = altered.get(place, _BY_KEY[key.get(symbol.pitch[0], 0)])
            center = get_center(symbol)
            clef = clefs.get(symbol.position, "")
            y = center and find_height(staff, symbol.position, clef, symbol.pitch, center[0])
            if symbol.lift in (empty, "N") and expected != empty and center and y is not None:
                sign = _read_sign(signs, center[0], y, unit, expected)
                if sign is None and expected in ("##", "bb"):  # it counts for the whole measure
                    sign = expected
                if sign in ("##", "bb"):
                    symbol = copy.copy(symbol)  # noqa: PLW2901
                    symbol.lift = sign
            altered[place] = symbol.lift
        result.append(symbol)
    return result
