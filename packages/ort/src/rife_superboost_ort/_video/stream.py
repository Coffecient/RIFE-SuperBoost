# SPDX-License-Identifier: MIT
"""Shared SDR conversion and bounded delivery for sequential video frontends."""

from collections import deque
from collections.abc import Callable, Generator, Iterable
from typing import TypeVar

import numpy as np

from .._runtime import Frame, Interpolator, Request

try:
    import cv2
except ImportError:
    cv2 = None  # PyAV also works with just NumPy.

T = TypeVar("T")

# Both paths use identical half bits, clipping and rounding. OpenCV added
# 16-bit LUT indices in 4.13; older installations can still use NumPy.
_fast_lut = cv2 is not None and (cv2.getVersionMajor(), cv2.getVersionMinor()) >= (4, 13)
TO_HALF = (np.arange(256, dtype=np.float32) / 255).astype(np.float16)
with np.errstate(invalid="ignore"):
    _values = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32)
    TO_BYTE = np.rint(np.clip(_values, 0, 1) * 255).astype(np.uint8)
    del _values


def to_rgbh(image: np.ndarray, *, bgr: bool = False) -> np.ndarray:
    if cv2 is None or not _fast_lut:
        channels = image.transpose(2, 0, 1)
        return TO_HALF[channels[::-1] if bgr else channels]
    planes = np.empty((3, *image.shape[:2]), dtype=np.uint8)
    cv2.split(image, tuple(planes[::-1] if bgr else planes))
    rows = planes.reshape(-1, image.shape[1])
    return cv2.LUT(rows, TO_HALF.view(np.uint16)).view(np.float16).reshape(planes.shape)


def from_rgbh(pixels: np.ndarray, *, bgr: bool = False) -> np.ndarray:
    bits = pixels.view(np.uint16)
    if cv2 is None or not _fast_lut:
        planes = TO_BYTE[bits]
        return np.ascontiguousarray((planes[::-1] if bgr else planes).transpose(1, 2, 0))
    planes = cv2.LUT(bits.reshape(-1, pixels.shape[2]), TO_BYTE).reshape(pixels.shape)
    return cv2.merge(tuple(planes[::-1] if bgr else planes))


def intervals(rsb: Interpolator, frames: Iterable[T], to_rgbh: Callable[[T], np.ndarray], *,
              pipelined: bool = False) -> Generator[tuple[T, np.ndarray | None, T | None], None, None]:
    """Each invocation owns one segment. Never read past the next requested pair."""
    source = object()
    pending: deque[tuple[T, Request, T]] = deque()
    previous = None
    try:
        for n, original in enumerate(frames):
            current = Frame((source, n), to_rgbh(original))
            if previous is not None:
                left, frame = previous
                pending.append((left, rsb.submit(frame, current), original))
            previous = original, current
            if len(pending) > (1 if pipelined else 0):
                start, request, end = pending.popleft()
                yield start, request.result(), end
        if pending:
            start, request, end = pending.popleft()
            yield start, request.result(), end
        if previous is not None:
            yield previous[0], None, None
    finally:
        # Early close, a decoder exception, or an invalid frame must not strand
        # a reservation. A failed inference may already have closed the runtime.
        for _, request, _ in pending:
            if request.pending:
                request.discard()
