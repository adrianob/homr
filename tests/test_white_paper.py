import unittest

import numpy as np

from homr.white_paper import whiten_paper


def make_page(paper: tuple[int, int, int]) -> np.ndarray:
    page = np.full((600, 400, 3), paper, dtype=np.uint8)
    page[100:500:20, 50:350] = 30  # Staff like lines
    return page


class TestWhitePaper(unittest.TestCase):
    def test_yellowed_paper_becomes_white_and_ink_stays_dark(self) -> None:
        white = whiten_paper(make_page((170, 210, 220)))

        self.assertEqual(white.shape, (600, 400, 3))
        self.assertGreater(white[50, 200].min(), 250)
        self.assertLess(white[100, 200].max(), 10)

    def test_shadow_goes(self) -> None:
        page = make_page((200, 200, 200))
        page[:, :200] = (page[:, :200] * 0.7).astype(np.uint8)

        white = whiten_paper(page)

        self.assertGreater(white[50, 60].min(), 250)
        self.assertGreater(white[50, 340].min(), 250)

    def test_white_page_stays_as_it_is(self) -> None:
        page = make_page((255, 255, 255))

        np.testing.assert_array_equal(whiten_paper(page), page)


if __name__ == "__main__":
    unittest.main()
