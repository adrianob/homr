import unittest

import cv2
import numpy as np

from homr.double_signs import _read_sign
from homr.type_definitions import NDArray

UNIT = 20
NOTE = (300.0, 200.0)


def page_with(*boxes: tuple[float, float, float, float]) -> NDArray:
    """Signs at x and y from the note with their width and height, all in staff spaces"""
    mask = np.zeros((400, 400), dtype=np.uint8)
    for x, y, width, height in boxes:
        left, top = NOTE[0] + (x - width / 2) * UNIT, NOTE[1] + (y - height / 2) * UNIT
        corner = int(left + width * UNIT) - 1, int(top + height * UNIT) - 1
        cv2.rectangle(mask, (int(left), int(top)), corner, 1, -1)
    return mask


def read(expected: str, *boxes: tuple[float, float, float, float]) -> str | None:
    return _read_sign(page_with(*boxes), *NOTE, UNIT, expected)


class TestDoubleSigns(unittest.TestCase):
    def test_a_natural_stays_one(self) -> None:
        self.assertEqual(read("#", (-1.5, 0, 0.7, 2.8)), "_")
        self.assertEqual(read("b", (-1.5, 0, 0.7, 2.8)), "_")

    def test_a_small_sign_is_a_double_sharp(self) -> None:
        self.assertEqual(read("#", (-1.5, 0, 1, 1)), "##")
        self.assertIsNone(read("b", (-1.5, 0, 1, 1)))

    def test_a_wide_sign_is_a_double_flat(self) -> None:
        self.assertEqual(read("b", (-1.8, -0.5, 1.7, 2.4)), "bb")
        self.assertIsNone(read("#", (-1.8, -0.5, 1.7, 2.4)))

    def test_two_flats_which_do_not_touch(self) -> None:
        self.assertEqual(read("b", (-1.3, -0.5, 0.8, 2.4), (-2.3, -0.5, 0.8, 2.4)), "bb")

    def test_two_naturals_of_a_chord_which_touch(self) -> None:
        self.assertIsNone(read("b", (-1.5, 0, 0.8, 2.8), (-2.2, -1.5, 0.8, 2.8)))

    def test_the_sign_of_another_note(self) -> None:
        self.assertIsNone(read("#", (-1.5, 1, 1, 1)))
        self.assertIsNone(read("#", (1.5, 0, 1, 1)))
        self.assertIsNone(read("#"))
