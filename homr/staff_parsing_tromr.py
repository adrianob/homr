import os

from homr.model import Staff
from homr.simple_logging import eprint
from homr.transformer.configs import Config, scans_config
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol, is_upper_or_has_no_position
from homr.type_definitions import NDArray

# HOMR_SCANS=0 reads everything with the original model, to compare them
READ_SCANS = os.environ.get("HOMR_SCANS", "1") != "0"

original: Staff2Score | None = None
of_scans: Staff2Score | None = None


def parse_staff_tromr(staff: Staff, staff_image: NDArray, config: Config) -> list[EncodedSymbol]:
    return predict_best(staff_image, staff=staff, config=config)


def predict_best(org_image: NDArray, staff: Staff, config: Config) -> list[EncodedSymbol]:
    """
    Grand staffs are read by the model that learnt from scans. It saw hardly any single staffs,
    so the original one reads those, and the few grand staffs on which the other repeats itself
    without end.
    """
    global original, of_scans  # noqa: PLW0603
    if staff.is_grandstaff and READ_SCANS:
        if of_scans is None:
            of_scans = Staff2Score(scans_config(config))
        result = of_scans.predict(org_image)
        if not of_scans.decoder.stuck:
            return result
        eprint("The model for scans got stuck, so the original one reads this staff")

    if original is None:
        original = Staff2Score(config)
    result = original.predict(org_image)
    if staff.is_grandstaff:
        return result
    return [r for r in result if is_upper_or_has_no_position(r.position)]
