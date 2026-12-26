"""
How much of a sharp, flat or natural the page shows next to a note.

The transformer sometimes repeats an accidental from an earlier measure where none is
printed. The segmentation finds the signs without knowing the music, so it can tell.
"""

from homr.type_definitions import NDArray

# Before the note, in staff spaces. The signs of a chord stand next to each other.
_BEFORE = 4.5
# Above and below the note, in staff spaces
_AROUND = 1.6


def area_of_sign(signs: NDArray, center: tuple[float, float], unit: float) -> float:
    """
    The area of the signs before a note in squares of a staff space, a whole one has about 1.
    signs is the mask of clefs and accidentals, center the place of the note in it.
    """
    x, y = center
    top, bottom = max(0, int(y - _AROUND * unit)), max(0, int(y + _AROUND * unit))
    left, right = max(0, int(x - _BEFORE * unit)), max(0, int(x))
    return float((signs[top:bottom, left:right] > 0).sum() / unit**2)
