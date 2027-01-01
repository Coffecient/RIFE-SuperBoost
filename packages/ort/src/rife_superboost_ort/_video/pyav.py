# SPDX-License-Identifier: MIT
"""Double the presentation rate of one decoded SDR segment, including VFR."""

from collections.abc import Generator, Iterable, Iterator
from contextlib import closing
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
from av import VideoFrame

from .._runtime import Interpolator
from .stream import from_rgbh, intervals, to_rgbh


@dataclass(slots=True)
class _Sample:
    pts: int
    duration: int
    tick: Fraction
    rgb: np.ndarray


def _samples(frames: Iterable[VideoFrame]) -> Iterator[_Sample]:
    base = previous = None
    for frame in frames:
        pts = frame.pts
        if pts is None or (previous is not None and pts <= previous):
            raise ValueError("Expected strictly increasing decoded PTS; start a new segment after seek")
        if not frame.time_base or frame.time_base <= 0:
            raise ValueError("Expected a positive time_base on every decoded frame")
        if base is None:
            base = frame.time_base
        elif frame.time_base != base:
            raise ValueError("Expected one time_base per decoded segment")
        previous = pts
        # A decoder may recycle pixels, and an RGB24 view can alias the input.
        rgb = frame.to_ndarray(format="rgb24", copy=True)
        yield _Sample(pts, frame.duration, base / 2, rgb)


def _output(rgb: np.ndarray, pts: int, duration: int, tick: Fraction) -> VideoFrame:
    frame = VideoFrame.from_numpy_buffer(rgb, format="rgb24")
    frame.time_base = tick
    frame.pts = pts
    frame.duration = duration
    return frame


def interpolate_2x(rsb: Interpolator, frames: Iterable[VideoFrame], *, pipelined: bool = False,
                   last_duration: int | None = None) -> Generator[VideoFrame, None, None]:
    """Yield independent RGB24 originals and midpoints in presentation order.

    Feed decoded frames (not packets) from one segment. Close the iterator before
    seeking or switching sources. PTS and durations use half the input time base;
    gaps of an odd number of ticks split exactly. Hold the last image for its declared duration
    or the previous gap. Override with last_duration in positive input ticks,
    required for a single frame without duration. Audio and HDR are out of scope.
    """
    if last_duration is not None and (type(last_duration) is not int or last_duration <= 0):
        raise ValueError("last_duration must be a positive integer in input ticks")
    pairs = intervals(rsb, _samples(frames), lambda s: to_rgbh(s.rgb), pipelined=pipelined)
    gap = 0
    with closing(pairs):
        for left, middle, right in pairs:
            if right is None:
                gap = last_duration or (left.duration if left.duration > 0 else gap)
                if gap <= 0:
                    raise ValueError("A single frame without duration needs last_duration")
                # Copy before yielding: the consumer can immediately modify the first output.
                second = left.rgb.copy()
            else:
                assert middle is not None
                gap = right.pts - left.pts
                second = from_rgbh(middle)
            yield _output(left.rgb, 2 * left.pts, gap, left.tick)
            yield _output(second, 2 * left.pts + gap, gap, left.tick)
