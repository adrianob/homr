# ruff: noqa: S101, PLR2004
import cv2
import numpy as np

from homr.bounding_boxes import BoundingEllipse
from homr.model import MultiStaff, Note, Staff, StaffPoint
from homr.octave_lines import (
    OctaveLine,
    add_octave_shifts,
    assign_octave_lines,
    find_octave_lines,
)
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

UNIT = 16


def _page(figure: str | None = "8", dash: int = 3, hidden: range = range(0)) -> NDArray:
    page = np.full((500, 1000), 230, np.uint8)
    for i in range(5):
        cv2.line(page, (50, 250 + i * UNIT), (950, 250 + i * UNIT), 0, 2)
    if figure:
        cv2.putText(page, figure, (200, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.0, 0, 3)
    for x in range(240, 700, 12 if dash < 5 else 28):
        if x not in hidden:
            cv2.rectangle(page, (x, 150), (x + dash, 152), 0, -1)
    return page


def _staff_at(y: float) -> MultiStaff:
    lines = [y + i * UNIT for i in range(5)]
    return MultiStaff([Staff([StaffPoint(float(x), lines, 0) for x in range(50, 960, 10)])], [])


def _staffs() -> list[MultiStaff]:
    return [_staff_at(250.0)]


def test_dotted_and_dashed_lines_are_found() -> None:
    for dash in (3, 14):
        [line] = find_octave_lines(_page(dash=dash), UNIT)
        assert abs(line.start - 200) < 8
        assert abs(line.end - 700) < 30


def test_a_slur_across_the_line_does_not_end_it() -> None:
    [line] = find_octave_lines(_page(hidden=range(400, 460)), UNIT)
    assert line.end > 650


def test_an_8_with_a_pedal_line_through_it_is_known_from_another_line() -> None:
    crossed = _page(figure="8va")
    cv2.line(crossed, (60, 142), (930, 142), 0, 2)
    assert [line.has_figure for line in find_octave_lines(crossed, UNIT)] == [False]
    both = np.vstack([_page(figure="8va"), crossed])
    assert [line.has_figure for line in find_octave_lines(both, UNIT)] == [True, True]


def _solid(figure: str = "8", left: bool = False, bow: int = 0) -> NDArray:
    page = _page(figure=figure)
    page[140:160, 236:] = 230
    for x in range(240, 700):
        y = 150 - round(bow * (1 - ((x - 470) / 230) ** 2))
        page[y : y + 2, x] = 0
    page[152:170, 698:700] = 0
    if left:
        page[150:152, 60:190] = 0
    return page


def test_a_solid_line_is_one_if_it_starts_at_an_8() -> None:
    [line] = find_octave_lines(_solid(), UNIT)
    assert line.has_figure
    assert abs(line.start - 200) < 8
    assert abs(line.end - 700) < 5
    assert find_octave_lines(_solid(figure="3"), UNIT) == []


def test_the_bracket_of_an_octuplet_is_no_octave_line() -> None:
    assert find_octave_lines(_solid(left=True), UNIT) == []


def test_a_slur_after_a_fingering_is_no_octave_line() -> None:
    assert find_octave_lines(_solid(bow=12), UNIT) == []


def test_dashes_after_a_word_are_no_octave_line_even_if_another_line_is() -> None:
    both = np.vstack([_page(figure="8va"), _page(figure="rit")])
    assert [line.has_figure for line in find_octave_lines(both, UNIT)] == [True, False]


def _shifted(symbols: list[EncodedSymbol], page: NDArray, x: dict[str, float]) -> list[str]:
    staffs = _staffs()
    lines = assign_octave_lines(page, staffs).get(id(staffs[0].staffs[0]), [])
    result = add_octave_shifts(symbols, lines, lambda s: x.get(s.pitch, x.get(s.rhythm)), UNIT)
    return [s.rhythm if s.rhythm.startswith("octave") else s.pitch for s in result]


def test_dashes_without_an_8_need_the_transformer_to_agree() -> None:
    start = EncodedSymbol("octaveShift_8va", "_", "_", "_", "_", "upper")
    notes = [_note(p) for p in ("C5", "D5", "E5")]
    x = {"C5": 100.0, "D5": 400.0, "E5": 800.0, "octaveShift_8va": 205.0}
    for figure in (None, "c"):
        page = _page(figure=figure)
        assert _shifted(notes, page, x) == ["C5", "D5", "E5"]
        with_start = [notes[0], start, *notes[1:]]
        assert _shifted(with_start, page, x) == [
            "C5", "octaveShift_8va", "D5", "octaveShiftStop", "E5",
        ]  # fmt: skip


def test_a_line_replaces_what_the_transformer_reports() -> None:
    wrong = [
        EncodedSymbol(r, "_", "_", "_", "_", "upper")
        for r in ("octaveShift_8va", "octaveShiftStop")
    ]
    notes = [_note(p) for p in ("C5", "D5", "E5")]
    x = {"C5": 300.0, "D5": 400.0, "E5": 800.0, "octaveShift_8va": 790, "octaveShiftStop": 810}
    assert _shifted([notes[0], notes[1], wrong[0], notes[2], wrong[1]], _page(), x) == [
        "octaveShift_8va", "C5", "D5", "octaveShiftStop", "E5",
    ]  # fmt: skip


START, STOP = (
    EncodedSymbol(r, "_", "_", "_", "_", "upper") for r in ("octaveShift_8va", "octaveShiftStop")
)


def test_a_short_shift_without_a_line_stays_only_if_it_ends() -> None:
    note = _note("C5")
    assert add_octave_shifts([START, note, STOP], [], lambda _: 0.0, 10) == [START, note, STOP]
    assert add_octave_shifts([START, note], [], lambda _: 0.0, 10) == [note]


def test_a_long_shift_without_a_line_is_made_up() -> None:
    notes = [START, _note("C5"), _note("D5"), STOP]
    x = {"C5": 300.0, "D5": 600.0, "octaveShift_8va": 600.0}
    nothing = _page(figure=None, hidden=range(1000))
    assert _shifted(notes, nothing, x) == ["C5", "D5"]
    # The dashes are there, only the start isn't where the transformer has it
    assert _shifted(notes, _page(figure=None), x) == [
        "octaveShift_8va", "C5", "D5", "octaveShiftStop",
    ]  # fmt: skip


def test_an_8_without_a_line_is_not_an_octave_line() -> None:
    page = _page()
    page[140:160, 235:] = 230
    assert find_octave_lines(page, UNIT) == []


def test_a_line_above_a_staff_is_8va() -> None:
    staffs = _staffs()
    lines = assign_octave_lines(_page(), staffs)
    [(_, position, token)] = lines[id(staffs[0].staffs[0])]
    assert (position, token) == ("upper", "octaveShift_8va")


def _note(pitch: str, position: str = "upper") -> EncodedSymbol:
    return EncodedSymbol("note_4", pitch, "_", "_", "_", position)


def _between(staff_above: float, staff_below: float) -> tuple[str, str]:
    """Where the line of a page belongs which has staffs this many units above and below it."""
    y = find_octave_lines(_page(), UNIT)[0].y
    staffs = [_staff_at(y - (staff_above + 4) * UNIT), _staff_at(y + staff_below * UNIT)]
    lines = assign_octave_lines(_page(), staffs)
    for name, staff in zip(("above", "below"), staffs, strict=True):
        for _, _, token in lines.get(id(staff.staffs[0]), []):
            return name, token
    raise AssertionError("not assigned")


def test_a_line_between_two_systems_belongs_to_the_high_notes_below_it() -> None:
    assert _between(3, 7.5) == ("below", "octaveShift_8va")
    assert _between(3, 9.8) == ("above", "octaveShift_8vb")


def test_low_notes_above_a_line_have_it_rather_than_others_below_it() -> None:
    page = _page()
    y = find_octave_lines(page, UNIT)[0].y
    staffs = [_staff_at(y - 7 * UNIT), _staff_at(y + 8 * UNIT)]
    for staff, height in zip(staffs, (5.5, 1.0), strict=True):
        point = staff.staffs[0].grid[0]
        box = BoundingEllipse(((400, point.y[0] + height * UNIT), (20, 16), 0), np.zeros((1, 1)))
        staff.staffs[0].add_symbol(Note(box, 0, None, None))
    lines = assign_octave_lines(page, staffs)
    [(_, _, token)] = lines[id(staffs[0].staffs[0])]
    assert token == "octaveShift_8vb"


def test_only_covered_notes_are_shifted() -> None:
    notes = [_note(p) for p in ("C5", "D5", "E5", "F5")]
    x = {id(n): 100.0 * i for i, n in enumerate(notes)}
    line = (OctaveLine(95, 205, 0), "upper", "octaveShift_8va")
    result = add_octave_shifts(notes, [line], lambda s: x[id(s)], 10)
    assert [s.rhythm for s in result] == [
        "note_4", "octaveShift_8va", "note_4", "note_4", "octaveShiftStop", "note_4",
    ]  # fmt: skip


def test_a_line_over_no_notes_changes_nothing() -> None:
    notes = [_note("C3", "lower")]
    line = (OctaveLine(0, 100, 0), "upper", "octaveShift_8va")
    assert add_octave_shifts(notes, [line], lambda _: 50.0, 10) == notes
