# SPDX-License-Identifier: MIT
"""Execution contract for the single-producer request loop."""

from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

from ._pixels import CudaPixels, HostPixels
from ._sessions import Sessions


class OrderedBackend(Protocol):
    """Completion of submission N fences all reads up to and including N.

    Results may be collected out of order. A parallel implementation must join
    its work into this ordered timeline before reporting completion. The cache
    only remembers the most recent reader, not a set of parallel dependencies.
    """

    def submit(self, misses: list[tuple[int, HostPixels | CudaPixels]], left: int, right: int, t: float, out: int) -> None:
        """Snapshot misses before Host return or stream-ordered reuse; encode and synthesize."""
        ...

    def done(self, slot: int) -> bool:
        """Nonblocking compute status. Do not start Host readback."""
        ...

    def wait(self, slot: int) -> None:
        """Fence reads and surface errors; leave the result available for later collection."""
        ...

    def collect(self, slot: int, out: HostPixels) -> None:
        """Fence reads and deliver visible pixels. No access to out after returning."""
        ...

    def close(self) -> None:
        """Drain even partially submitted work before releasing any referenced memory."""
        ...


class DeviceBackend(OrderedBackend, Protocol):
    def borrow(self, slot: int, stream):
        """Order the consumer after synthesis and return a view of the visible output."""
        ...

    def release(self, slot: int, stream) -> None:
        """Extend the slot fence to cover the consumer's final read."""
        ...


class OrderedWorker:
    """Adapt synchronous ORT calls to ordered submission; the caller bounds outstanding slots."""

    def __init__(self, depth):
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rsb-ort")
        self._outputs = [None] * depth
        self._failure = None

    def submit(self, slot, fn, *args):
        self._outputs[slot] = self._pool.submit(self._run, fn, args)

    def _run(self, fn, args):
        if self._failure is not None:
            raise RuntimeError("Earlier inference failed") from self._failure
        try:
            return fn(*args)
        except Exception as exc:
            self._failure = exc
            raise

    def done(self, slot):
        return self._outputs[slot].done()

    def result(self, slot):
        return self._outputs[slot].result()

    def close(self):
        self._pool.shutdown(wait=True)


def create_backend(sessions: Sessions, shape: tuple[int, int, int], slots: int, depth: int) -> OrderedBackend:
    if sessions.info.execution == "cpu":
        from ._host import HostBackend
        return HostBackend(sessions, shape, slots, depth)
    if sessions.info.execution == "migraphx":
        from ._migraphx import MIGraphXBackend
        return MIGraphXBackend(sessions, shape, slots, depth)
    if sessions.info.execution == "cuda":
        from ._gpu import GpuBackend
        return GpuBackend(sessions, shape, slots, depth)
    raise ValueError(f"Unsupported execution mode: {sessions.info.execution}")
