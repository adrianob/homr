import unittest

from homr.music_xml import model as m
from homr.music_xml.passes import convert_ties
from homr.music_xml.slurs import pair_slurs


def note(start: int, *slurs: str, staff: int = 1, voice: int = 1, dot: bool = False) -> m.Note:
    return m.Note(
        staff,
        voice,
        m.Pitch("C", "4"),
        start=start,
        duration=1,
        slurs=[m.Slur(s, staff) for s in slurs],
        articulations=["staccato"] if dot else [],
    )


def slurs(*measures: list[m.Note]) -> list[tuple[int, str, int | None]]:
    """The place of each end, counted over all notes, its type and number"""
    part = m.Part("P1", True)
    for notes in measures:
        measure = m.Measure(len(part.measures) + 1)
        measure.items.extend(notes)
        part.measures.append(measure)
    pair_slurs(part)
    notes = [n for measure in measures for n in measure]
    return [(i, s.type, s.number) for i, n in enumerate(notes) for s in n.slurs]


PAIR = [(0, "start", 1), (1, "stop", 1)]


class TestSlurs(unittest.TestCase):
    def test_overlapping_slurs_keep_their_own_ends(self) -> None:
        first, second = note(0, "start"), note(1, "start", voice=2)
        ends = [note(2, "stop"), note(3, "stop", voice=2)]
        self.assertEqual(
            slurs([first, second, *ends]),
            [(0, "start", 1), (1, "start", 2), (2, "stop", 1), (3, "stop", 2)],
        )

    def test_a_slur_can_go_to_the_other_hand(self) -> None:
        self.assertEqual(slurs([note(0, "start", staff=2)], [note(0, "stop")], [note(0)]), PAIR)

    def test_a_beginning_without_an_end_is_left_out(self) -> None:
        def other() -> list[m.Note]:
            return [note(0, "start"), note(1, "stop")]

        found = slurs([note(0, "start"), note(1)], other(), other(), [note(0), note(1, "stop")], [])
        self.assertEqual([i for i, _, _ in found], [2, 3, 4, 5])

    def test_a_long_slur_stays(self) -> None:
        found = slurs([note(0, "start")], [note(0)], [note(0)], [note(0, "stop")])
        self.assertEqual([i for i, _, _ in found], [0, 3])

    def test_the_other_half_can_be_on_another_page(self) -> None:
        found = slurs(
            [note(0, "stop")],
            [note(0)],
            [note(0, "start", staff=2), note(1, "start"), note(2, "stop")],
        )
        # Its number is not used again before the page ends
        self.assertEqual(found, [(0, "stop", 1), (2, "start", 1), (3, "start", 2), (4, "stop", 2)])

    def test_dots_under_a_curve_are_no_tie(self) -> None:
        for dots, ties in (((True, True), 0), ((True, False), 2), ((False, False), 2)):
            part, measure = m.Part("P1", False), m.Measure(1)
            measure.items += [note(0, "start", dot=dots[0]), note(1, "stop", dot=dots[1])]
            part.measures.append(measure)
            convert_ties(part)
            self.assertEqual(sum(len(n.ties) for n in measure.notes()), ties)
