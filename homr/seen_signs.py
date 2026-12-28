"""
How much of a sharp, flat or natural the page shows next to a note.

The transformer sometimes repeats an accidental from an earlier measure where none is
printed. The segmentation finds the signs without knowing the music, so it can tell.
Both take the number of a finger for a flat at times, but a number is not as tall and
has no upright stroke.
"""

import cv2
import numpy as np

from homr.type_definitions import NDArray

# Before the note, in staff spaces. The signs of a chord stand next to each other.
_BEFORE = 4.5
# Above and below the note, in staff spaces
_AROUND = 1.6
# With this much of it there, it's no number
_CLEAR = 0.7
# In staff spaces. Sharps, flats and naturals have 2.3 or more, numbers up to 1.8.
_TALL = 2.1
# A thin sign falls into pieces, but each is on a stroke of 1.75 or more. Those of numbers
# have up to 1.25, stems are longer.
_STROKE = 1.5, 3.7
# How dark ink is, against the paper
_INK = 0.6


def area_of_sign(
    signs: NDArray,
    center: tuple[float, float],
    unit: float,
    image: NDArray,
    is_small: bool = False,
) -> float:
    """
    The area of the signs before a note in squares of a staff space, a whole one has about 1.
    signs is the mask of clefs and accidentals in image, center the place of the note there.
    If there is little, only pieces of something as tall as a sign count, unless it is_small.
    """
    x, y = center
    top, bottom = max(0, int(y - _AROUND * unit)), max(0, int(y + _AROUND * unit))
    left, right = max(0, int(x - _BEFORE * unit)), max(0, int(x))
    area = float((signs[top:bottom, left:right] > 0).sum() / unit**2)
    if is_small or not 0 < area < _CLEAR:
        return area
    # Most of a sign can be outside, as the place of the note is not exact
    more = int(_STROKE[1] * unit)
    above, before = max(0, top - more), max(0, left - more)
    around = np.s_[above : bottom + more, before : right + more]
    ink = image[around] < _INK * np.percentile(image[::7, ::7], 60)
    part = (signs[around] > 0).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(part, connectivity=8)
    window = labels[top - above : bottom - above, left - before : right - before]
    return sum(
        float((window == piece).sum()) / unit**2
        for piece in range(1, count)
        if stats[piece][cv2.CC_STAT_HEIGHT] >= _TALL * unit
        or _is_on_stroke(ink, stats[piece], unit)
    )


def _is_on_stroke(ink: NDArray, piece: NDArray, unit: float) -> bool:
    left, top, width, height = piece[:4]
    for column in ink[:, max(0, left - 2) : left + width + 2].T:
        edges = np.flatnonzero(np.diff(np.concatenate([[0], column, [0]]).astype(np.int8)))
        for start, end in zip(edges[::2], edges[1::2], strict=True):
            is_beside = start < top + height and end > top
            if is_beside and _STROKE[0] * unit <= end - start <= _STROKE[1] * unit:
                return True
    return False
