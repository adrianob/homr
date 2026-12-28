import cv2
import numpy as np
from PIL import Image, ImageFilter

from homr.type_definitions import NDArray

# Paper from here on is white enough. With hardly any other the page stays as it is.
WHITE = 250
HARDLY_ANY = 0.05
# Below the first share of the paper's brightness it is all ink, above the second all paper
INK, PAPER = 0.30, 0.86
# The paper is looked at this much smaller, in steps wide enough to look past beams and noteheads
SMALLER = 8
# Nothing is compared with paper darker than this
DARKEST = 40


def whiten_paper(image: NDArray) -> NDArray:
    """
    Makes the paper of old scans white. Every place is compared with the paper around it,
    so shadows and stains go too.
    """
    gray = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).convert("L")
    if min(gray.size) < SMALLER:
        return image
    paper = (
        gray.reduce(SMALLER)
        .filter(ImageFilter.MaxFilter(9))
        .filter(ImageFilter.MedianFilter(9))
        .filter(ImageFilter.GaussianBlur(6))
    )
    if (np.asarray(paper) < WHITE).mean() < HARDLY_ANY:
        return image
    around = np.asarray(paper.resize(gray.size, Image.Resampling.BILINEAR), np.float32)
    share = np.asarray(gray, np.float32) / np.maximum(around, DARKEST)
    white = (np.clip((share - INK) / (PAPER - INK), 0, 1) * 255).astype(np.uint8)
    return cv2.cvtColor(white, cv2.COLOR_GRAY2BGR)
