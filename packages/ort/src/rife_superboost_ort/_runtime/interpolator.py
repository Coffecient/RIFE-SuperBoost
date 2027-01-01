# SPDX-License-Identifier: MIT
"""Single-producer request API. Input identity and output ownership are independent."""

from __future__ import annotations

from collections import deque
from collections.abc import Hashable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import TYPE_CHECKING, cast, overload

import numpy as np

from .backends.base import DeviceBackend, create_backend
from .pixels import CudaPixels, HostPixels, validate, validate_stream
from .sessions import open_sessions

if TYPE_CHECKING:
    import torch

# A device view consumes the request on entry, but reserves the slot until
# retirement. Do not keep Request -> Interpolator alive after the caller leaves.
_LEASED = object()


@dataclass(frozen=True, eq=False)
class Frame:
    """Stable content identity (e.g. source revision + frame number) and visible RGBH planes."""

    key: Hashable
    pixels: HostPixels | CudaPixels


@dataclass(frozen=True)
class Stats:
    """Cumulative work submitted, not elapsed time or the number of results collected."""

    encodes: int = 0
    syntheses: int = 0
    hits: int = 0


class Request:
    """A single-use output reservation. Compute completion does not initiate readback."""

    def __init__(self, owner: Interpolator, slot: int):
        self._owner = owner
        self._slot = slot

    @property
    def pending(self) -> bool:
        """Still owned by this request, even if computation has already finished."""
        return self._owner._pending[self._slot] is self

    def _check(self):
        if not self.pending:
            raise RuntimeError("Request was already collected, discarded or closed")

    def done(self) -> bool:
        self._check()
        return self._owner._backend.done(self._slot)

    @overload
    def result(self, out: np.ndarray | None = None) -> np.ndarray: ...

    @overload
    def result(self, out: HostPixels) -> HostPixels: ...

    def result(self, out: HostPixels | None = None) -> HostPixels:
        """Wait for this result and transfer it to caller-owned memory."""
        self._check()
        if out is None:
            out = np.empty(self._owner._shape, dtype=np.float16)
        else:
            validate(out, self._owner._shape, output=True)
        self._owner._finish(self._slot, out)
        return out

    @contextmanager
    def device_result(self, stream: torch.cuda.Stream) -> Iterator[torch.Tensor]:
        """Consume once on stream. The read-only view is invalidated on block exit."""
        self._check()
        if self._owner.info.execution != "cuda":
            raise ValueError("Device results require CUDA execution")
        validate_stream(stream)
        import torch

        backend = cast(DeviceBackend, self._owner._backend)
        try:
            view = backend.borrow(self._slot, stream)
        except Exception:
            self._owner.close()
            raise
        self._owner._pending[self._slot] = _LEASED
        try:
            with torch.cuda.stream(stream):
                yield view
        finally:
            if self._owner._backend is None:
                # A close inside the block drained the backend but not this consumer.
                # Keep the view and the backend's pool alive until the reads finish.
                stream.synchronize()
            else:
                try:
                    backend.release(self._slot, stream)
                except Exception:
                    stream.synchronize()
                    self._owner.close()
                    raise
                self._owner._returned.append(self._slot)
            # End the borrow even if the caller's `as` variable stays in scope.
            view.set_()

    def discard(self) -> None:
        self._check()
        self._owner._finish(self._slot, None)


class Interpolator:
    """One fixed visible size, two ORT sessions and at most two uncollected requests."""

    def __init__(self, model_dir: str | Path, *, width: int, height: int, backend: str = "auto",
                 acceleration: str | Path | None = None, cache_dir: str | Path | None = None,
                 amd_ep_library: str | Path | None = None, amd_device_id: int | None = None,
                 amd_device_index: int | None = None):
        sessions = open_sessions(model_dir, width, height, backend=backend,
                                 acceleration=acceleration, cache_dir=cache_dir, amd_ep_library=amd_ep_library,
                                 amd_device_id=amd_device_id, amd_device_index=amd_device_index)
        self.info = sessions.info
        self._shape = (3, height, width)
        self._slots: dict[Hashable, int] = {}  # oldest use first
        self._readers: list[int | None] = [None] * 3
        self._pending: list[object | None] = [None] * 2  # free, pending Request, or _LEASED
        self._returned: deque[int] = deque()  # device leases returned, not necessarily GPU-complete
        self._stats = Stats()
        self._backend = create_backend(sessions, self._shape, len(self._readers), len(self._pending))

    @property
    def stats(self) -> Stats:
        return self._stats

    def _reserve(self, left, right):
        """Pin both requested keys before LRU eviction, even if only the right is cached."""
        misses = []
        indices = []
        for frame in (left, right):
            key = frame.key
            if key in self._slots:
                slot = self._slots.pop(key)
            else:
                if len(self._slots) < len(self._readers):
                    slot = len(self._slots)
                else:
                    victim = next(k for k in self._slots if k not in (left.key, right.key))
                    slot = self._slots.pop(victim)
                    # Two disjoint pairs need four inputs. Wait for the last
                    # reader, not for the caller to collect an unrelated output.
                    reader = self._readers[slot]
                    if reader is not None:
                        self._backend.wait(reader)
                misses.append((slot, frame.pixels))
            self._slots[key] = slot
            indices.append(slot)
        return indices, misses

    def submit(self, left: Frame, right: Frame, t: float = 0.5) -> Request:
        """Snapshot misses before Host return or subsequent use on the producer's CUDA stream."""
        if self._backend is None:
            raise RuntimeError("Interpolator is closed")
        if not isinstance(t, Real) or not 0 < t < 1 or not 0 < np.float32(t) < 1:
            raise ValueError("t must be strictly between 0 and 1 in FP32")
        for frame in (left, right):
            if not isinstance(frame, Frame):
                raise TypeError("Expected Frame(key, pixels)")
            hash(frame.key)
            if isinstance(frame.pixels, CudaPixels):
                if self.info.execution != "cuda":
                    raise ValueError("Device inputs require CUDA execution")
                frame.pixels.validate(self._shape)
            else:
                validate(frame.pixels, self._shape)
        if None not in self._pending and self._returned:
            # Retire only under pressure. Both the input readers and the output
            # consumer must be finished before reclaiming their reservations.
            self._finish(self._returned.popleft(), None)
        if None not in self._pending:
            raise BufferError("Collect or discard a request before submitting another")
        out = self._pending.index(None)
        try:
            pair, misses = self._reserve(left, right)
            self._backend.submit(misses, *pair, float(np.float32(t)), out)
        except Exception:
            self.close()  # a partially encoded slot must never become a cache hit
            raise
        for slot in pair:
            self._readers[slot] = out
        self._pending[out] = request = Request(self, out)
        stats = self._stats
        self._stats = Stats(stats.encodes + len(misses), stats.syntheses + 1, stats.hits + 2 - len(misses))
        return request

    @overload
    def interpolate(self, left: Frame, right: Frame, t: float = 0.5,
                    out: np.ndarray | None = None) -> np.ndarray: ...

    @overload
    def interpolate(self, left: Frame, right: Frame, t: float = 0.5,
                    out: HostPixels | None = None) -> HostPixels: ...

    def interpolate(self, left: Frame, right: Frame, t: float = 0.5,
                    out: HostPixels | None = None) -> HostPixels:
        if out is not None:
            validate(out, self._shape, output=True)
        return self.submit(left, right, t).result(out)

    def _finish(self, slot, out):
        try:
            if out is None:
                self._backend.wait(slot)
            else:
                self._backend.collect(slot, out)
        except Exception:
            self.close()
            raise
        # OrderedBackend fences earlier readers even on reverse collection.
        for i, reader in enumerate(self._readers):
            if reader == slot:
                self._readers[i] = None
        self._pending[slot] = None

    def close(self) -> None:
        """Drain outstanding work without copying unclaimed pixels back to Host."""
        backend = getattr(self, "_backend", None)
        if backend is not None:
            self._backend = None
            self._pending[:] = [None] * len(self._pending)
            self._slots.clear()
            backend.close()

    def __enter__(self):
        if self._backend is None:
            raise RuntimeError("Interpolator is closed")
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()
