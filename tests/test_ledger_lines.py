import unittest

import cv2
import numpy as np

from homr.ledger_lines import correct_far_notes, find_reach
from homr.model import MultiStaff, Staff, StaffPoint
from homr.staff_parsing import _calculate_region
from homr.staff_regions import StaffRegions
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

UNIT = 12
TOP = 200
BOTTOM = TOP + 4 * UNIT


def build_staff(top: int = TOP) -> Staff:
    lines = [float(top + i * UNIT) for i in range(5)]
    return Staff([StaffPoint(x, lines, 0) for x in range(20, 580, 20)])


def build_page(ledger_lines: int, below: bool = True) -> NDArray:
    """A staff and a note on the last one of its ledger lines"""
    page = np.full((500, 600), 255, dtype=np.uint8)
    for i in range(5):
        page[TOP + i * UNIT, 20:580] = 0
    edge, step = (BOTTOM, UNIT) if below else (TOP, -UNIT)
    for i in range(1, ledger_lines + 1):
        page[edge + i * step, 289:313] = 0
    head = edge + ledger_lines * step
    cv2.ellipse(page, (301, head), (8, 5), -20, 0, 360, (0,), -1)
    cv2.line(page, (308, head), (308, edge), (0,), 1)
    return page


class TestLedgerLines(unittest.TestCase):
    def test_a_note_far_below_the_staff_is_in_the_region(self) -> None:
        staff = build_staff()
        region = _calculate_region(staff, StaffRegions([MultiStaff([staff], [])]), build_page(6))
        self.assertGreater(region[3], BOTTOM + 7 * UNIT)
        self.assertEqual(region[1], TOP - 4 * UNIT)

    def test_a_note_far_above_the_staff_is_in_the_region(self) -> None:
        staff = build_staff()
        page = build_page(6, below=False)
        region = _calculate_region(staff, StaffRegions([MultiStaff([staff], [])]), page)
        self.assertLess(region[1], TOP - 7 * UNIT)
        self.assertEqual(region[3], BOTTOM + 4 * UNIT)

    def test_the_region_ends_at_the_next_staff(self) -> None:
        staff, following = build_staff(), build_staff(BOTTOM + 5 * UNIT)
        regions = StaffRegions([MultiStaff([staff], []), MultiStaff([following], [])])
        self.assertEqual(_calculate_region(staff, regions, build_page(6))[3], BOTTOM + 5 * UNIT)

    def test_a_staff_found_twice_keeps_its_region(self) -> None:
        staff, again = build_staff(), build_staff(TOP + UNIT)
        regions = StaffRegions([MultiStaff([staff], []), MultiStaff([again], [])])
        for one in (staff, again):
            region = _calculate_region(one, regions, build_page(0))
            self.assertLessEqual(region[1], one.min_y)
            self.assertGreaterEqual(region[3], one.max_y)

    def test_notes_which_fit_change_nothing(self) -> None:
        for lines in range(5):
            self.assertEqual(find_reach(build_page(lines), build_staff()), (0, 0))

    def test_the_lines_must_not_have_gaps(self) -> None:
        page = build_page(6)
        page[BOTTOM + 2 * UNIT - 2 : BOTTOM + 2 * UNIT + 3, 280:306] = 255
        self.assertEqual(find_reach(page, build_staff()), (0, 0))

    def test_long_lines_are_no_ledger_lines(self) -> None:
        page = build_page(0)
        for i in range(1, 7):
            page[BOTTOM + i * UNIT, 100:400] = 0
        self.assertEqual(find_reach(page, build_staff()), (0, 0))

    def test_the_gap_between_two_staffs_does_not_count(self) -> None:
        upper = build_staff(TOP - 10 * UNIT)
        grand_staff = upper.merge(build_staff())
        page = build_page(6)
        above, below = find_reach(page, grand_staff)
        self.assertEqual(above, 0)
        self.assertAlmostEqual(below, 7.5 * UNIT)
        symbols = [EncodedSymbol("clef_F4", position="lower"), note("D1", 301, position="lower")]
        result = correct_far_notes(page, grand_staff, symbols, lambda s: s.coordinates)
        self.assertEqual(result[1].pitch, "B0")


def note(
    pitch: str, x: float, lift: str = "_", position: str = "upper", y: float = BOTTOM + 5 * UNIT
) -> EncodedSymbol:
    """A note as the transformer names it, and where it saw it"""
    return EncodedSymbol("note_4", pitch, lift, "_", "_", position, (x, y))


def read(page: NDArray, *symbols: EncodedSymbol, clef: str = "clef_F4") -> list[str]:
    """The notes after correcting them, with a key of two sharps"""
    signs = [EncodedSymbol(clef, position="upper"), EncodedSymbol("keySignature_2")]
    result = correct_far_notes(page, build_staff(), [*signs, *symbols], lambda s: s.coordinates)
    return [s.pitch + s.lift for s in result if s.rhythm.startswith("note")]


class TestCorrectFarNotes(unittest.TestCase):
    def test_counts_the_ledger_lines_below(self) -> None:
        self.assertEqual(read(build_page(6), note("D1", 301)), ["B0_"])
        self.assertEqual(read(build_page(5), note("D1", 301)), ["D1_"])

    def test_counts_the_ledger_lines_above(self) -> None:
        page = build_page(6, below=False)
        self.assertEqual(read(page, note("C7", 304, y=TOP - 5 * UNIT), clef="clef_G2"), ["D7_"])

    def test_a_note_which_hangs_below_its_last_line(self) -> None:
        page = build_page(5)
        page[BOTTOM + 5 * UNIT + 1 :, :] = 255
        page[BOTTOM + 4 * UNIT + 2 : BOTTOM + 5 * UNIT - 1, :307] = 255
        cv2.ellipse(page, (301, BOTTOM + 5 * UNIT + UNIT // 2), (8, 5), -20, 0, 360, (0,), -1)
        self.assertEqual(read(page, note("D1", 301)), ["C1#"])

    def test_the_head_itself_is_no_ledger_line(self) -> None:
        page = build_page(4, below=False)
        last = TOP - 4 * UNIT
        cv2.ellipse(page, (301, last), (8, 6), 0, 0, 360, (255,), -1)
        page[last, 289:313] = 0
        cv2.ellipse(page, (301, last - UNIT // 2 - 1), (8, 7), 0, 0, 360, (0,), -1)
        self.assertEqual(read(page, note("A6", 301, y=TOP - 4 * UNIT), clef="clef_G2"), ["A6_"])

    def test_the_place_of_the_note_counts_and_not_its_name(self) -> None:
        self.assertEqual(read(build_page(6), note("G2", 301)), ["B0_"])
        chord = [note("G2", 301, y=BOTTOM), EncodedSymbol("chord"), note("A2", 301)]
        self.assertEqual(read(build_page(6), *chord), ["G2_", "B0_"])

    def test_lines_a_bit_further_apart_than_measured(self) -> None:
        page = build_page(0)
        for i in range(1, 7):
            last = BOTTOM + round(i * UNIT * 1.05)
            page[last, 289:313] = 0
        cv2.ellipse(page, (301, last), (8, 5), -20, 0, 360, (0,), -1)
        self.assertEqual(read(page, note("D1", 301)), ["B0_"])

    def test_keeps_an_accidental_which_was_read(self) -> None:
        self.assertEqual(read(build_page(6), note("D1", 301, "b")), ["B0b"])

    def test_only_the_lowest_note_of_a_chord_is_the_far_one(self) -> None:
        chord = [note("D1", 301), EncodedSymbol("chord"), note("D2", 301, y=BOTTOM + UNIT)]
        self.assertEqual(read(build_page(6), *chord), ["B0_", "D2_"])

    def test_leaves_other_notes_alone(self) -> None:
        self.assertEqual(read(build_page(6), note("D1", 200)), ["D1_"])
        self.assertEqual(read(build_page(6), note("G2", 301, y=BOTTOM)), ["G2_"])
        self.assertEqual(read(build_page(4), note("D1", 301)), ["D1_"])
