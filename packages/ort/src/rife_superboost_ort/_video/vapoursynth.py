# SPDX-License-Identifier: MIT
"""Pull-driven 2x interpolation of VapourSynth Host RGBH frames."""

from __future__ import annotations

from collections.abc import Callable
from threading import Lock, get_ident
from time import perf_counter_ns

import numpy as np
import vapoursynth as vs

from .._runtime import Frame, Interpolator


def _planes(frame: vs.VideoFrame):
    # VS planes need not be adjacent or tightly packed. Keep the frame alive
    # until submit/result returns; neither operation retains these views.
    return np.asarray(frame[0]), np.asarray(frame[1]), np.asarray(frame[2])


def interleave_originals(originals: vs.VideoNode, doubled: vs.VideoNode) -> vs.VideoNode:
    """Bypass pointwise postprocessing for originals, including the final hold.

    Pass the source at delivery size and the lazy 2x graph in the same format,
    colour space and memory domain. Only real odd frames are pulled from it.
    """
    if (doubled.num_frames != 2 * originals.num_frames or doubled.fps != 2 * originals.fps
            or not originals.width or not originals.height or originals.format is None
            or originals.width != doubled.width or originals.height != doubled.height
            or originals.format != doubled.format
            or getattr(originals, "gpu_resident", False) != getattr(doubled, "gpu_resident", False)):
        raise ValueError("Expected a matching fixed-format source and its 2x delivery graph")
    # SelectEvery restores source durations before Interleave halves both
    # branches. No frame callback or lookahead is needed, even for VFR.
    odd = doubled.std.SelectEvery(cycle=2, offsets=1, modify_duration=True)
    mids = odd[:-1] + originals[-1] if originals.num_frames > 1 else originals
    return vs.core.std.Interleave([originals, mids], modify_duration=True)


def interpolate_2x(rsb: Interpolator, clip: vs.VideoNode, *, source: str | None = None,
                   trace: Callable[[dict], None] | None = None) -> vs.VideoNode:
    """Return a lazy 2N-frame node. Keep rsb open and exclusive to the active graph.

    Each graph has a fresh cache namespace, even if its diagnostic source label
    is reused after a seek. trace receives one dict per actual selector call,
    not per player request: VS may cache frames or merge simultaneous reads.
    """
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("Expected a VapourSynth VideoNode")
    if (not clip.width or not clip.height or clip.format is None or clip.format.id != vs.RGBH
            or getattr(clip, "gpu_resident", False)):
        raise ValueError("A fixed-size Host RGBH clip is required")
    if not 1 <= clip.num_frames <= (2**31 - 1) // 2:
        raise ValueError("The doubled frame count must fit a VapourSynth node")

    namespace = object()
    new_frame = vs.core.create_video_frame
    last = clip.num_frames - 1
    label = source if source is not None else f"vs-{perf_counter_ns()}"
    active = 0
    counter = Lock()
    driver = Lock()

    def select(n: int, f: vs.VideoFrame | list[vs.VideoFrame]) -> vs.VideoFrame:
        nonlocal active
        if trace is not None:
            entered = perf_counter_ns()
            with counter:
                active += 1
                concurrent = active
        submitted = collected = None
        try:
            if isinstance(f, vs.VideoFrame):
                kind, output = "original", f
            else:
                left, right = f
                # Some streaming hosts supply zero-duration dummy frames.
                if n == last or left.props.get("_DurationNum") == 0 or right.props.get("_DurationNum") == 0:
                    kind, output = "tail", left
                else:
                    # All visible pixels will be overwritten. A writable view
                    # of left.copy() would first copy every shared plane.
                    kind = "midpoint"
                    output = new_frame(vs.RGBH, left.width, left.height)
                    target = _planes(output)
                    a = Frame((namespace, n), _planes(left))
                    b = Frame((namespace, n + 1), _planes(right))
                    # Worker threads may change with every callback. Only the
                    # actual midpoint owns the runtime; originals never wait.
                    with driver:
                        request = rsb.submit(a, b)
                        if trace is not None:
                            submitted = perf_counter_ns()
                        request.result(target)
                        if trace is not None:
                            collected = perf_counter_ns()
        finally:
            if trace is not None:
                with counter:
                    active -= 1
        if trace is not None:
            trace(dict(source=label, n=2 * n + (kind != "original"), kind=kind,
                       left=n, right=n + (kind == "midpoint"), active=concurrent, thread=get_ident(),
                       entered_ns=entered, submitted_ns=submitted, collected_ns=collected,
                       returned_ns=perf_counter_ns()))
        return output

    std = vs.core.std
    originals = clip if trace is None else std.ModifyFrame(clip, clip, select)
    following = clip[1:] + clip[-1] if last else clip
    midpoints = std.ModifyFrame(clip, [clip, following], select)
    # Preserve the native property map without copying pixels through Python.
    midpoints = std.CopyFrameProps(midpoints, clip)
    # Interleave halves each frame's actual duration, also for VFR (fps=0/0).
    return std.Interleave([originals, midpoints], modify_duration=True)
