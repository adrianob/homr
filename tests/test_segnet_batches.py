from collections.abc import Iterator

import numpy as np
import pytest

from homr.segmentation import inference_segnet
from homr.type_definitions import NDArray


class FakeSegnet:
    """Calls every pixel brighter than half a notehead (2), and remembers the sizes it was given."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def run(self, batch: NDArray) -> NDArray:
        self.sizes.append(len(batch))
        return np.where(batch[:, 0] > 128, 2, 0).astype(np.uint8)


@pytest.fixture
def segnet(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeSegnet]:
    fake = FakeSegnet()
    monkeypatch.setattr(inference_segnet, "_segnet_inference", fake)
    yield fake


@pytest.mark.parametrize("shape", [(64, 64), (96, 128), (160, 96)])
def test_every_batch_has_the_same_size(segnet: FakeSegnet, shape: tuple[int, int]) -> None:
    """Other sizes can end the process on macOS (a Metal texture that is too high)."""
    image = np.zeros(shape, dtype=np.uint8)
    image[-20:, -20:] = 255  # in the last patch, which shares its batch with the filling
    _, _, _, notehead, _ = inference_segnet.inference(image, False, 8, 32, 64)
    assert set(segnet.sizes) == {8}
    assert np.array_equal(notehead, (image > 128).astype(np.uint8))
