import unittest

from homr.model import Staff, StaffPoint


def _staff(xs: range, top: float, slope: float = 0.0) -> Staff:
    return Staff([StaffPoint(x, [top + 10 * i + slope * x for i in range(5)], 0) for x in xs])


class TestStaffEdges(unittest.TestCase):
    def test_grand_staff_keeps_the_start_only_one_staff_has(self) -> None:
        for upper, lower in (
            (_staff(range(90, 1000, 10), 100), _staff(range(210, 1000, 10), 300)),
            (_staff(range(210, 1000, 10), 100), _staff(range(90, 1000, 10), 300)),
        ):
            merged = upper.merge(lower)
            self.assertEqual((merged.min_x, merged.max_x), (90, 990))
            self.assertTrue(all(len(p.y) == 10 for p in merged.grid))
            self.assertEqual(merged.grid[0].y, merged.grid[-1].y)

    def test_missing_part_runs_in_parallel(self) -> None:
        upper = _staff(range(90, 1000, 10), 100, slope=0.05)
        lower = _staff(range(210, 900, 10), 300, slope=0.05)
        merged = upper.merge(lower)
        for point in (merged.grid[0], merged.grid[-1]):
            self.assertAlmostEqual(point.y[5], 300 + 0.05 * point.x)
