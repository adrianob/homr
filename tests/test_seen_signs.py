import unittest

import numpy as np

from homr.music_xml_generator import XmlGeneratorArguments, generate_xml
from homr.seen_signs import area_of_sign
from homr.transformer.vocabulary import EncodedSymbol

UNIT = 10


def page_with_sign(x: int, y: int) -> np.ndarray:
    mask = np.zeros((200, 300), dtype=np.uint8)
    mask[y - 13 : y + 13, x - 4 : x + 4] = 1
    return mask


class TestSeenSigns(unittest.TestCase):
    def test_a_sign_before_the_note_is_seen(self) -> None:
        self.assertGreater(area_of_sign(page_with_sign(135, 100), (150, 100), UNIT), 1)

    def test_signs_elsewhere_do_not_count(self) -> None:
        for x, y in ((170, 100), (90, 100), (135, 150)):
            self.assertEqual(area_of_sign(page_with_sign(x, y), (150, 100), UNIT), 0)

    def test_a_note_at_the_edge_of_the_page(self) -> None:
        self.assertEqual(area_of_sign(page_with_sign(135, 100), (0, 0), UNIT), 0)

    def test_it_is_written_for_printed_signs_only(self) -> None:
        def note(lift: str) -> EncodedSymbol:
            symbol = EncodedSymbol("note_4", "F4", lift, "_", "_", "upper")
            symbol.image_coordinates = (10, 20)
            symbol.sign_area = 0.0
            return symbol

        clef = EncodedSymbol("clef_G2", ".", ".", ".", ".", "upper")
        xml = generate_xml(XmlGeneratorArguments(), [[clef, note("#"), note("#")]], "")
        comments = [str(c.text) for n in xml.iter("note") for c in n if not isinstance(c.tag, str)]
        self.assertEqual(comments, [" imgpos: 10, 20 sign: 0.00 ", " imgpos: 10, 20 "])
