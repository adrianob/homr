"""
Finds notes which are so far away from their staff that they would be cut off.

The transformer gets a strip of the page around the staff. It ends a few staff spaces away
from it, so that the notes stay large and nothing of the next staff is in the picture. The
head of a note on more ledger lines than that is not in the strip, and the transformer then
has to guess it from its stem.

Even when it sees them, the transformer doesn't know the names of notes which are that rare:
it calls everything below D1 a D1, or gives it any other name. Their ledger lines tell the
name, so they are counted.
"""

import copy
import re
from collections.abc import Callable, Iterator

import cv2
import numpy as np

from homr.circle_of_fifths import key_signature_alters
from homr.model import Staff
from homr.transformer.vocabulary import EncodedSymbol, empty, nonote
from homr.type_definitions import NDArray

# Staff spaces around the staff which are always in the strip
MARGIN = 4

# No piano has a note further away from its staff
_MAX_LEDGER_LINES = 10
# The head hangs below the last ledger line, together with a dot or an accent
_ROOM_FOR_NOTE = 1.5
# In staff spaces. A note head is about 1.3 wide and its ledger lines 1.9. Two heads next to
# each other share a longer one.
_WIDTH = (1.5, 3.6)
# The transformer must have seen the note at least this far away from the staff, in staff
# spaces. The name it gives to it can be any.
_MIN_DISTANCE = 3

_LETTERS = "CDEFGAB"
_PITCH = re.compile(r"[A-G]\d$")
_CLEF = re.compile(r"clef_([GFC])(\d)")
_CLEF_NOTES = {"G": "G4", "F": "F3", "C": "C4"}


def find_reach(gray: NDArray, staff: Staff) -> tuple[float, float]:
    """
    How far the notes reach above and below the staff, in pixels. 0 if they are in the strip
    anyway.
    """
    unit = _get_staff_space(staff)
    dashes = _keep_dashes(_is_ink(gray), unit)
    return _reach(dashes, staff, unit, 0, -1), _reach(dashes, staff, unit, -1, 1)


def _get_staff_space(staff: Staff) -> float:
    """average_unit_size of a grand staff contains the gap between its staffs"""
    return float(np.median([(p.y[4] - p.y[0]) / 4 for p in staff.grid]))


def _is_ink(gray: NDArray) -> NDArray:
    level, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return gray <= level


def _keep_dashes(ink: NDArray, unit: float) -> NDArray:
    """Horizontal runs of ink which are as long as a ledger line"""
    padded = np.pad(ink.astype(np.int8), ((0, 0), (1, 1)))
    steps = np.diff(padded, axis=1)
    rows, starts = np.nonzero(steps == 1)
    _, ends = np.nonzero(steps == -1)
    lengths = ends - starts
    fits = (lengths >= _WIDTH[0] * unit) & (lengths <= _WIDTH[1] * unit)
    result = np.zeros_like(padded, dtype=np.int8)
    np.add.at(result, (rows[fits], starts[fits]), 1)
    np.add.at(result, (rows[fits], ends[fits]), -1)
    return np.cumsum(result, axis=1)[:, :-2] > 0


def _count_lines(
    dashes: NDArray, staff: Staff, unit: float, line: int, direction: int
) -> tuple[NDArray, NDArray, NDArray]:
    """
    For every column of the page along the staff: its x position, the number of ledger lines
    which follow each other from the outer line of the staff, and the y position of the last
    of them. It goes from line to line, so that a small error in the unit doesn't add up.
    """
    height, width = dashes.shape
    x = np.arange(max(0, int(staff.min_x)), min(width, int(staff.max_x) + 1))
    y = np.interp(x, [p.x for p in staff.grid], [p.y[line] for p in staff.grid])
    tolerance = max(1, round(0.15 * unit))
    in_a_row = np.ones(len(x), dtype=bool)
    counts = np.zeros(len(x), dtype=int)
    nearest_first = sorted(range(-tolerance, tolerance + 1), key=abs)
    for i in range(1, _MAX_LEDGER_LINES + 1):
        expected = np.round(y + direction * unit).astype(int)
        found = np.zeros(len(x), dtype=bool)
        at = expected.copy()
        for offset in nearest_first:
            row = expected + offset
            inside = (row >= 0) & (row < height)
            here = ~found & inside & dashes[np.clip(row, 0, height - 1), x]
            at[here] = row[here]
            found |= here
        in_a_row &= found
        if not in_a_row.any():
            break
        counts[in_a_row] = i
        y[in_a_row] = at[in_a_row]
    return x, counts, y


def _reach(dashes: NDArray, staff: Staff, unit: float, line: int, direction: int) -> float:
    count = int(_count_lines(dashes, staff, unit, line, direction)[1].max(initial=0))
    return (count + _ROOM_FOR_NOTE) * unit if count > MARGIN else 0


def correct_far_notes(
    gray: NDArray,
    staff: Staff,
    symbols: list[EncodedSymbol],
    get_center: Callable[[EncodedSymbol], tuple[float, float] | None],
) -> list[EncodedSymbol]:
    """
    Names the notes which are further away from their staff than the transformer knows by
    their ledger lines. get_center tells where a symbol is on the page.
    """
    unit = _get_staff_space(staff)
    ink = _is_ink(gray)
    dashes = _keep_dashes(ink, unit)
    bottom_position = "lower" if staff.is_grandstaff else "upper"
    pitches: dict[int, tuple[str, str]] = {}
    for position, line, direction in (("upper", 0, -1), (bottom_position, -1, 1)):
        x, counts, last_lines = _count_lines(dashes, staff, unit, line, direction)
        if counts.max(initial=0) <= MARGIN:
            continue
        for indices, clef, key in _chords(symbols, position):
            centers = {i: get_center(symbols[i]) for i in indices}
            seen = {i: center for i, center in centers.items() if center is not None}
            edge = _edge_of_staff(clef, direction)
            if not seen or edge is None:
                continue
            index = max(
                seen, key=lambda i: (direction * seen[i][1], -direction * _step(symbols[i].pitch))
            )
            symbol, center = symbols[index], seen[index]
            line_of_staff = np.interp(
                center[0], [p.x for p in staff.grid], [p.y[line] for p in staff.grid]
            )
            if direction * (center[1] - line_of_staff) < _MIN_DISTANCE * unit:
                continue
            near = np.abs(x - center[0]) <= unit
            count = int(counts[near].max(initial=0))
            if count <= MARGIN:
                continue
            at = np.flatnonzero(near & (counts == count))
            last_line = last_lines[at[len(at) // 2]]
            hangs = _is_head(ink, last_line + direction * 0.7 * unit, x[at[0]], x[at[-1]], unit)
            name = _name(edge - direction * (2 * count + hangs))
            if name != symbol.pitch:
                pitches[index] = name, _lift(symbol, name, key)
    result = []
    for i, symbol in enumerate(symbols):
        if i in pitches:
            symbol = copy.copy(symbol)  # noqa: PLW2901
            symbol.pitch, symbol.lift = pitches[i]
        result.append(symbol)
    return result


def _chords(
    symbols: list[EncodedSymbol], position: str
) -> Iterator[tuple[list[int], str, dict[str, int]]]:
    """The notes of every chord in one staff, with the clef and the key signature in force"""
    clef, key = "", key_signature_alters(0)
    notes: list[int] = []
    in_chord = False
    for i, symbol in enumerate(symbols):
        if symbol.rhythm == "chord":
            in_chord = True
            continue
        if not in_chord and notes:
            yield notes, clef, key
            notes = []
        in_chord = False
        if symbol.rhythm.startswith("clef") and symbol.position in (position, nonote, empty):
            clef = symbol.rhythm
        elif symbol.rhythm.startswith("keySignature"):
            key = key_signature_alters(int(symbol.rhythm.split("_")[1]))
        elif symbol.rhythm.startswith("note") and symbol.position == position:
            if _PITCH.match(symbol.pitch):
                notes.append(i)
    if notes:
        yield notes, clef, key


def _is_head(ink: NDArray, y: float, left: int, right: int, unit: float) -> bool:
    """If there is a note head at this height, and not only a stem or a dot"""
    row = round(y)
    if not 0 <= row < len(ink):
        return False
    padded = np.pad(ink[row, left : right + 1].astype(np.int8), 1)
    steps = np.diff(padded)
    lengths = np.flatnonzero(steps == -1) - np.flatnonzero(steps == 1)
    return bool(lengths.max(initial=0) >= 0.7 * unit)


def _step(pitch: str) -> int:
    return int(pitch[1:]) * 7 + _LETTERS.index(pitch[0])


def _name(step: int) -> str:
    return f"{_LETTERS[step % 7]}{step // 7}"


def _edge_of_staff(clef: str, direction: int) -> int | None:
    """The note on the lowest line of the staff, or on the highest one"""
    match = _CLEF.match(clef)
    if match is None:
        return None
    lowest = _step(_CLEF_NOTES[match[1]]) - 2 * (int(match[2]) - 1)
    return lowest if direction > 0 else lowest + 8


def _lift(symbol: EncodedSymbol, name: str, key: dict[str, int]) -> str:
    """An accidental which was read stays, otherwise the key signature counts for the new name"""
    by_key = {-1: "b", 0: empty, 1: "#"}
    read = empty if symbol.lift == "N" else symbol.lift
    if read != by_key[key.get(symbol.pitch[0], 0)]:
        return symbol.lift
    return by_key[key.get(name[0], 0)]
