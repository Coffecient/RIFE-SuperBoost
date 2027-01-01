# SPDX-License-Identifier: MIT
"""Double a stream of OpenCV BGR8 images using ordinary host memory."""

from collections.abc import Generator, Iterable
from contextlib import closing

import numpy as np

from .._runtime import Interpolator
from .stream import from_rgbh, intervals, to_rgbh


def _snapshot(image: np.ndarray) -> np.ndarray:
    if not isinstance(image, np.ndarray) or image.dtype != np.uint8:
        raise TypeError("Expected a uint8 OpenCV BGR image")
    if image.ndim != 3 or image.shape[2] != 3 or not image.size:
        raise ValueError("Expected a non-empty HWC BGR image with three channels")
    # The decoder can overwrite even a contiguous array on the next read.
    return image.copy()


def interpolate_2x(rsb: Interpolator, frames: Iterable[np.ndarray], *,
                   pipelined: bool = False) -> Generator[np.ndarray, None, None]:
    """Yield independent BGR8 images: A, AB, B, BC, C, C.

    Input may be a padded ROI or a reused capture buffer. Start a new
    iterator after a seek or source change. Close it on early exit to
    discard any outstanding request before reusing the interpolator.
    """
    copies = map(_snapshot, frames)
    with closing(intervals(rsb, copies, lambda x: to_rgbh(x, bgr=True), pipelined=pipelined)) as pairs:
        for left, mid, _ in pairs:
            second = left.copy() if mid is None else from_rgbh(mid, bgr=True)
            yield left
            yield second
