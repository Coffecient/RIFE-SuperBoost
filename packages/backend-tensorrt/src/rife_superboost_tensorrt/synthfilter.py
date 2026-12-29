# SPDX-License-Identifier: MIT
"""Keep a warmed TensorRT worker across SynthFilter's repeated VPY evaluations."""

from __future__ import annotations

from threading import Lock
from typing import TYPE_CHECKING
import weakref

from rife_superboost._protocol import FrameView
from rife_superboost.api import _frame_view, _interpolate
from rife_superboost.errors import InferenceError
from rife_superboost.models import resolve_model
from .backend import TensorRT, TensorRTSession

if TYPE_CHECKING:
    import vapoursynth as vs


# The probe and main VSScript have separate globals and VS cores. Only transfer
# a worker, never a frame or node. Do not keep either script alive on shutdown.
_Key = tuple[TensorRT, str, int, int]
_probes: weakref.WeakValueDictionary[_Key, Playback] = weakref.WeakValueDictionary()
_lock = Lock()


class _Binding:
    """A live selector owns an exclusive binding, even during a late flush."""

    def __init__(self, session: TensorRTSession) -> None:
        self._session = session
        self.run = session.run
        self.run_ahead = session.run_ahead
        self.lookahead = session.lookahead
        self.close = session.close

    def offer_frame(self, source: int, frame: FrameView) -> None:
        # The upstream observer can outlive the selector during a flush.
        # Keep this binding alive until its last offer has returned.
        self._session.offer_frame(source, frame)


def _prepare(key: _Key) -> TensorRTSession:
    import vapoursynth as vs

    config, model, width, height = key
    worker = config.create_session(resolve_model(model), width, height)
    try:
        # Never pull a future sample from the live decoder during negotiation.
        fmt = vs.RGBH if config._input_bytes == 2 else vs.RGBS
        blank = vs.core.std.BlankClip(width=width, height=height, format=fmt, length=1).get_frame(0)
        result = blank.copy()
        src, dst = _frame_view(blank), _frame_view(result, True)
        # Capture a sequential rotation (including wraparound) up to the
        # graph LRU limit. The first run_ahead also allocates its staging.
        count = 1
        if config.cuda_graph and worker.reuse_encoding:
            stats = worker.statistics()
            count = min(stats["slots"], stats["synthesis_graph_limit"])
        for i in range(max(1, count)):
            if worker.lookahead:
                worker.run_ahead(src, src, dst, None, i)
            else:
                worker.run(src, src, dst, 0.5, frame_ids=(i, i + 1))
        worker.reset()
        return worker
    except Exception:
        worker.close()
        raise


class Playback:
    """Retain one instance in each SynthFilter script's globals, not in builtins."""

    def __init__(self) -> None:
        self._key: _Key | None = None
        self._worker: TensorRTSession | None = None
        self._binding: weakref.ReferenceType[_Binding] | None = None

    def _withdraw_probe(self) -> None:
        if self._key is not None and _probes.get(self._key) is self:
            del _probes[self._key]

    def prime(self, backend: TensorRT, model: str, width: int, height: int, sample_bytes: int) -> None:
        """Warm once during auxiliary negotiation, before the playback clock starts."""
        key = backend.for_input(sample_bytes), model, width, height
        if key == self._key:
            return  # Includes probes after handoff, e.g. when stopping playback.
        with _lock:
            self._withdraw_probe()
            self._worker = None
            self._key = None
        worker = _prepare(key)
        with _lock:
            self._key, self._worker = key, worker
            _probes[key] = self

    def _acquire(self, key: _Key) -> _Binding:
        with _lock:
            self._withdraw_probe()
            busy = self._binding is not None and self._binding() is not None
            worker = self._worker if key == self._key and not busy else None
            self._worker = None
            if worker is None:
                probe = _probes.pop(key, None)
                if probe is not None:
                    worker, probe._worker = probe._worker, None

        # A seek restarts frame numbering at zero. Drain the prediction and
        # discard all RGB/features, but keep contexts, graphs and pinned buffers.
        if worker is not None:
            try:
                worker.reset()
            except InferenceError:
                worker.close()
                worker = None
        if worker is None:
            worker = _prepare(key)
        binding = _Binding(worker)
        self._key, self._worker = key, worker
        self._binding = weakref.ref(binding)
        return binding

    def interpolate(self, clip: vs.VideoNode, *, backend: TensorRT, model: str,
                    factor: int = 2, skip_prop: str | None = None,
                    source_tagged: bool = False) -> vs.VideoNode:
        """Attach a new graph. Enable flush detection only for a tagged SynthFilter source."""
        import vapoursynth as vs

        def acquire(width: int, height: int, sample_bytes: int) -> _Binding:
            return self._acquire((backend.for_input(sample_bytes), model, width, height))

        # During BeginFlush SynthFilter unblocks source requests with untagged
        # dummy frames. EndFlush waits for every old output, but delivers none.
        # Never infer those dummy pairs or feed them into the next prediction.
        draining = False

        def is_draining(frame: vs.VideoFrame) -> bool:
            nonlocal draining
            if "AVSF_SourceFrameNb" not in frame.props:
                draining = True
            return draining

        output = _interpolate(clip, factor, skip_prop, acquire,
                              is_draining=is_draining if source_tagged else None)
        if factor != 2 or clip.num_frames == 1:
            return output

        # Only SynthFilter pre-rolls the first pair. Use a graph dependency,
        # not get_frame(1): the decoder can't supply B until evaluation returns.
        # Present the original and midpoint at their unchanged timestamps.
        def original(n: int, f: list[vs.VideoFrame]) -> vs.VideoFrame:
            return f[0]

        first = output[:1]
        start = vs.core.std.ModifyFrame(first, [first, output[1:2]], original)
        return start + output[1:]
