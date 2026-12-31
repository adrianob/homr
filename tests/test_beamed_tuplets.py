import unittest

from homr.beamed_tuplets import restore_beamed_tuplets
from homr.transformer.vocabulary import EncodedSymbol


def read(text: str) -> list[EncodedSymbol]:
    """Notes of the right hand, those between brackets are under a beam"""
    result = []
    is_open = False
    for word in text.split():
        beam = "beamContinue" if is_open else "_"
        if word.startswith("["):
            beam, is_open = "beamStart", True
        elif word.endswith("]"):
            beam, is_open = "beamStop", False
        name = word.strip("[]")
        if name.startswith("|"):
            result.append(EncodedSymbol("barline"))
        elif name.startswith("M"):
            result.append(EncodedSymbol("timeSignature" + name[1:]))
        else:
            result.append(EncodedSymbol(f"note_{name}", "C5", "_", "_", beam, "upper"))
    return result


def restore(text: str) -> str:
    symbols = restore_beamed_tuplets(read(text))
    return " ".join(s.rhythm.split("_")[1] for s in symbols if s.rhythm.startswith("note"))


class TestBeamedTuplets(unittest.TestCase):
    def test_five_in_the_time_of_four(self) -> None:
        self.assertEqual(restore("M2/4 [16 16 16 16 16] 4 |"), "20 20 20 20 20 4")

    def test_a_triplet_with_a_dotted_note(self) -> None:
        self.assertEqual(restore("M2/4 [8. 16 8] 4 |"), "12. 24 12 4")

    def test_only_some_notes_were_read_as_members(self) -> None:
        self.assertEqual(restore("M2/4 [16 16 16 24 24 24] 4 |"), "24 24 24 24 24 24 4")

    def test_a_measure_which_works_out_stays(self) -> None:
        self.assertEqual(restore("M3/4 [8 8 8] [8 8 8] |"), "8 8 8 8 8 8")

    def test_which_of_two_beams_is_unknown(self) -> None:
        self.assertEqual(restore("M5/8 [8 8 8] [8 8 8] |"), "8 8 8 8 8 8")

    def test_without_a_time_signature(self) -> None:
        self.assertEqual(restore("[8 8 8] 4 |"), "8 8 8 4")
