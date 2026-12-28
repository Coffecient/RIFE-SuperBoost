# SPDX-License-Identifier: MIT
"""VapourSynth graph construction; GPU libraries load only for a selected backend."""

from __future__ import annotations

from collections import OrderedDict
from fractions import Fraction
from importlib.metadata import entry_points
from threading import Lock
from typing import Any, Callable, TYPE_CHECKING, cast

from ._protocol import FrameView, LookaheadSession, Session
from .errors import BackendNotInstalledError, DependencyError, RifeError
from .models import Model, resolve_model

if TYPE_CHECKING:
    import vapoursynth as vs


def capabilities() -> dict[str, Any]:
    """Report installed providers without loading GPU DLLs or creating a VS core."""
    return {"api_version": 2, "interface": "vapoursynth.VideoNode", "formats": ["RGBH", "RGBS"],
            "factor": {"min": 1, "max": 16, "integer_only": True}, "skip_prop": True,
            "precision": "configured by the backend, independent of VS storage format",
            "color_conversion": False, "backends": sorted(ep.name for ep in entry_points(group="rife_superboost.backends")),
            "models": sorted(ep.name for ep in entry_points(group="rife_superboost.models"))}


def _frame_view(
    frame: vs.VideoFrame,
    writable: bool = False
) -> FrameView:
    """Borrow a VS frame's plane addresses while its request holds strong references.

    Args:
        frame: VideoFrame kept alive by the caller.
        writable: Request writable output addresses rather than read addresses.
    """
    address = frame.get_write_ptr if writable else frame.get_read_ptr
    # VapourSynth raises on a NULL plane pointer instead of returning one.
    planes = cast("tuple[int, int, int]", (address(0).value, address(1).value, address(2).value))
    strides = (frame.get_stride(0), frame.get_stride(1), frame.get_stride(2))
    return FrameView(planes, strides, frame.width, frame.height, frame.format.bytes_per_sample)


class _ReadyFrames:
    """Observe only frames already requested by VS. Never pull or wait for a third input."""

    def __init__(self, offer: Callable[[int, FrameView], None]) -> None:
        self.frames: OrderedDict[int, vs.VideoFrame] = OrderedDict()
        self.lock = Lock()
        self.offer = offer
        self.wanted: int | None = None

    def observe(self, n: int, f: vs.VideoFrame) -> vs.VideoFrame:
        # Hold a frame reference, not a borrowed plane pointer. VS may finish
        # upstream requests out of order or far ahead of the current pair.
        with self.lock:
            self.frames[n] = f
            self.frames.move_to_end(n)
            if len(self.frames) > 4:
                self.frames.popitem(last=False)
            wanted = self.wanted == n
        if wanted:
            self.offer(n, _frame_view(f))
        return f

    def watch(self, n: int) -> vs.VideoFrame | None:
        with self.lock:
            frame = self.frames.get(n)
            self.wanted = n if frame is None else None
            return frame

    def stop(self) -> None:
        with self.lock:
            self.wanted = None


def interpolate(
    clip: vs.VideoNode,
    *,
    model: str | Model = "4.25",
    backend: Any,
    factor: int = 2,
    skip_prop: str | None = None
) -> vs.VideoNode:
    """Create an integer-factor CFR node using prepared precision assets.

    Args:
        clip: Constant-format VapourSynth RGBH or RGBS VideoNode with known CFR.
        model: Installed model ID or an explicit Model.from_file(...) descriptor.
        backend: Exact registered backend name (e.g. "tensorrt-cu13") or a configuration instance.
        factor: Integer multiplier in 1..16. One returns the source unchanged.
        skip_prop: Optional left-frame integer property. Nonzero repeats the left
            frame for that pair; absent means zero. None always interpolates.

    The node owns its worker through the registered callback. Original source
    frames keep their positions; the last frame occupies all final phases.
    Output count and fps are multiplied by factor, preserving CFR duration.
    Skip decisions are read at request time, never during graph construction.
    Single-frame clips and factor=1 do not load model or GPU dependencies.
    """
    def create_session(width: int, height: int, sample_bytes: int) -> Session:
        config = backend
        if isinstance(config, str):
            providers = entry_points(group="rife_superboost.backends")
            matches = providers.select(name=config)
            if not matches:
                available = ", ".join(sorted(providers.names)) or "(none)"
                raise BackendNotInstalledError(f"Unknown backend {config!r}. Available backends: {available}.")
            if len(matches) > 1:
                raise RifeError(f"Multiple providers registered the same backend name: {config!r}.")
            provider, = matches
            config = provider.load()()
        if not callable(getattr(config, "create_session", None)):
            raise TypeError("backend must name a provider or implement create_session(model, width, height)")
        select_input = getattr(config, "for_input", None)
        if callable(select_input):
            config = select_input(sample_bytes)
        return config.create_session(resolve_model(model), width, height)

    return _interpolate(clip, factor, skip_prop, create_session)


def _interpolate(
    clip: vs.VideoNode,
    factor: int,
    skip_prop: str | None,
    create_session: Callable[[int, int, int], Session],
    *,
    is_draining: Callable[[vs.VideoFrame], bool] | None = None,
) -> vs.VideoNode:
    """Build a fresh VS graph, acquiring the worker only after input validation."""
    # Validate arguments before loading GPU libraries or creating a VS core.
    try:
        import vapoursynth as vs
    except ImportError as error:
        raise DependencyError("RIFE-SuperBoost requires an existing VapourSynth Python environment") from error
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("clip must be a vapoursynth.VideoNode")
    if type(factor) is not int or not 1 <= factor <= 16:
        raise RifeError("factor must be an integer in 1..16")
    if skip_prop is not None and (not isinstance(skip_prop, str) or not skip_prop or "\0" in skip_prop):
        raise RifeError("skip_prop must be None or a nonempty property name without NUL")
    if clip.format is None or clip.format.id not in (vs.RGBH, vs.RGBS):
        if clip.format is not None and clip.format.color_family == vs.YUV:
            raise NotImplementedError("Built-in YUV/RGB conversion is not implemented; supply VS RGBH/RGBS")
        raise RifeError("A constant RGBH or RGBS clip is required")
    if not 1 <= clip.width <= 8192 or not 1 <= clip.height <= 8192:
        raise RifeError("Source width and height must be 1..8192 due to backend limitations")
    # NOTE: VapourSynth's signed 64-bit rational range is [-2**63, 2**63-1] for both numerator and denominator. The current implementation doesn't support live streaming or other continuous input.
    if not 1 <= clip.num_frames <= 2147483647 // factor or clip.fps_num <= 0 or clip.fps_den <= 0:
        raise RifeError("A finite CFR clip with a supported frame count is required")
    rate = Fraction(clip.fps_num * factor, clip.fps_den)
    if rate.numerator > 2**63 - 1 or rate.denominator > 2**63 - 1:
        raise RifeError("Output CFR rate exceeds VapourSynth's signed 64-bit rational range")

    # Load GPU libraries and create a VS core only after validating arguments.
    if factor == 1:  # No interpolation; return the source unchanged.
        return clip
    core = vs.core
    if clip.num_frames == 1:  # Single-frame clips cannot be interpolated; repeat the source for all phases.
        timeline = core.std.Interleave([clip] * factor)
        return core.std.AssumeFPS(timeline, fpsnum=rate.numerator, fpsden=rate.denominator)

    session = create_session(clip.width, clip.height, clip.format.bytes_per_sample)
    pipeline = session if (
        factor == 2 and clip.num_frames >= 3 and isinstance(session, LookaheadSession) and session.lookahead
    ) else None
    ready = _ReadyFrames(pipeline.offer_frame) if pipeline is not None else None
    previous: int | None = None

    def generate(
        n: int,
        f: list[vs.VideoFrame]
    ) -> vs.VideoFrame:
        """Produce one frame from per-request VS inputs and node-owned state.

        Args:
            n: Source index for 2x midpoints, otherwise the output frame index.
            f: Current/next source frames supplied by the upstream VS graph.
        """
        nonlocal previous
        source, phase = (n, 1) if factor == 2 else divmod(n, factor)
        left, right = f
        if not phase or source + 1 >= clip.num_frames:
            return left
        if is_draining is not None and (is_draining(left) or is_draining(right)):
            return left

        enabled = True
        if skip_prop is not None:
            value = left.props.get(skip_prop, 0)
            if not isinstance(value, int):
                raise RifeError(f"skip_prop {skip_prop!r} must contain one scalar integer, got {type(value).__name__}")
            enabled = value == 0
        result = left.copy()
        views = _frame_view(left), _frame_view(right), _frame_view(result, True)
        # ModifyFrame serializes this selector, but not the upstream observer.
        # On a seek, bypass or malformed future skip flag, don't speculate.
        sequential = enabled and previous == source - 1 and source + 2 < clip.num_frames
        if sequential and skip_prop is not None and ready is not None:
            next_flag = right.props.get(skip_prop, 0)
            sequential = isinstance(next_flag, int) and next_flag == 0
        if sequential and ready is not None and pipeline is not None:
            future = ready.watch(source + 2)
            try:
                pipeline.run_ahead(*views, _frame_view(future) if future is not None else None, source)
            finally:
                ready.stop()
        else:
            session.run(*views, phase / factor, frame_ids=(source, source + 1), enabled=enabled)
        previous = source if enabled else None
        return result

    try:
        if ready is not None:
            def observe(n: int, f: vs.VideoFrame) -> vs.VideoFrame:
                if is_draining is not None and is_draining(f):
                    return f
                return ready.observe(n, f)

            clip = core.std.ModifyFrame(clip, clip, observe)
        following = clip[1:] + clip[-1]
        if factor == 2:
            # An original (notably output 0 on every seek) needs no later
            # decoder sample and must not queue behind the GPU selector.
            midpoints = core.std.ModifyFrame(clip, [clip, following], generate)
            node = core.std.Interleave([clip, midpoints])
        else:
            timeline = core.std.Interleave([clip] * factor)
            next_timeline = core.std.Interleave([following] * factor)
            node = core.std.ModifyFrame(timeline, [timeline, next_timeline], generate)
        return core.std.AssumeFPS(node, fpsnum=rate.numerator, fpsden=rate.denominator)
    except Exception:
        session.close()
        raise
