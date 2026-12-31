import unittest

import numpy as np

from homr.music_xml import model as m
from homr.music_xml.passes import convert_ties
from homr.tie_curves import _keep_thin, measure_bow
from homr.type_definitions import NDArray

UNIT = 20
START, END = (100.0, 100.0), (260.0, 100.0)


def page_with_bow(height: float, thickness: int, left: float = 118, right: float = 242) -> NDArray:
    """A bow above two heads, which begins 0.6 staff spaces above their middle"""
    ink = np.zeros((200, 400), dtype=bool)
    for x in range(int(left), int(right)):
        t = (x - left) / (right - left)
        y = round(START[1] - (0.6 + 4 * height * t * (1 - t)) * UNIT)
        ink[y : y + thickness, x] = True
    return ink


def measure(ink: NDArray) -> float:
    return measure_bow(_keep_thin(ink, UNIT), START, END, UNIT)


def note(start: int, duration: int, voice: int, pitch: str = "F", **kwargs: int) -> m.Note:
    result = m.Note(staff=1, voice=voice, start=start, duration=duration, pitch=m.Pitch(pitch, "4"))
    for name, value in kwargs.items():
        setattr(result, name, value)
    return result


def tie(*measures: list[m.Note]) -> list[list[str]]:
    part = m.Part("P1", False)
    part.measures = [m.Measure(i + 1, items=list(notes)) for i, notes in enumerate(measures)]
    convert_ties(part)
    return [n.ties for notes in measures for n in notes]


class TestTieCurves(unittest.TestCase):
    def test_a_bow_is_seen(self) -> None:
        self.assertGreater(measure(page_with_bow(0.6, 4)), 0.95)

    def test_a_beam_is_no_bow(self) -> None:
        self.assertLess(measure(page_with_bow(0.3, 11)), 0.5)

    def test_a_staff_line_is_no_bow(self) -> None:
        ink = np.zeros((200, 400), dtype=bool)
        ink[88:90] = True
        self.assertLess(measure(ink), 0.88)

    def test_a_bow_to_another_note_is_shorter(self) -> None:
        self.assertLess(measure(page_with_bow(0.6, 4, right=180)), 0.7)

    def test_a_seen_tie_goes_to_another_voice(self) -> None:
        ties = tie([note(0, 2, 1, tie_start=1), note(1, 1, 2, "A"), note(2, 2, 2, tie_stop=1)])
        self.assertEqual(ties, [["start"], [], ["stop"]])

    def test_a_tie_over_the_end_of_a_line(self) -> None:
        ties = tie([note(0, 4, 1, tie_start=0)], [note(0, 4, 2, tie_stop=0)])
        self.assertEqual(ties, [["start"], ["stop"]])

    def test_a_note_which_ended_before_is_not_held(self) -> None:
        ties = tie([note(0, 1, 1, tie_start=1), note(1, 1, 1, "A"), note(2, 2, 1, tie_stop=1)])
        self.assertEqual(ties, [[], [], []])

    def test_both_ends_of_a_curve_in_two_voices(self) -> None:
        first, second = note(0, 4, 1), note(0, 4, 2)
        first.slurs, second.slurs = [m.Slur("start", 1)], [m.Slur("stop", 1)]
        self.assertEqual(tie([first], [second]), [["start"], ["stop"]])
        self.assertEqual(first.slurs + second.slurs, [])
