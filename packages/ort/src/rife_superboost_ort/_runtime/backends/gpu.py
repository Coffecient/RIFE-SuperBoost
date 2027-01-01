# SPDX-License-Identifier: MIT
"""Ordered CUDA execution with Host staging or stream-ordered device I/O."""

from functools import cached_property

import numpy as np
import onnxruntime as ort
import torch

from .base import OrderedWorker
from ..pixels import CudaPixels, copy_pixels


def _bind(session, feeds, output):
    """All bound tensors are private fixed allocations retained for the session lifetime."""
    io = session.io_binding()
    for name, tensor in feeds.items():
        dtype = np.float16 if tensor.dtype == torch.float16 else np.float32
        io.bind_input(name, "cuda", 0, dtype, tuple(tensor.shape), tensor.data_ptr())
    dtype = np.float16 if output.dtype == torch.float16 else np.float32
    io.bind_output(session.get_outputs()[0].name, "cuda", 0, dtype, tuple(output.shape), output.data_ptr())
    return io


def _copy_planes(dst, src):
    # Rows include any right-hand padding. Each plane remains contiguous even
    # when the device-side batch has extra rows below the visible region.
    for channel in range(3):
        dst[channel].copy_(src[channel], non_blocking=True)


class _HostStaging:
    """Allocate pinned planes only if the caller actually crosses the Host boundary."""

    def __init__(self, slots, height, width, pitch):
        host = dict(dtype=torch.float16, pin_memory=True, device="cpu")
        self.source = [torch.zeros((3, height, pitch), **host) for _ in range(slots)]
        self.target = torch.empty((3, height, pitch), **host)
        self.input_views = [x.numpy()[:, :, :width] for x in self.source]
        self.output_view = self.target.numpy()[:, :, :width]


class GpuBackend:
    def __init__(self, sessions, shape, slots, depth):
        self._encoder = sessions.encoder
        self._synthesis = sessions.synthesis
        self._compute = sessions.stream
        self._upload = torch.cuda.Stream(device=0)
        self._download = torch.cuda.Stream(device=0)
        self._options = ort.RunOptions()
        self._worker = None
        if sessions.async_iobinding:
            self._options.add_run_config_entry("disable_synchronize_execution_providers", "1")
        else:
            self._worker = OrderedWorker(depth)
        _, self._h, self._w = shape
        pw, ph = sessions.info.padded_wh
        self._uploaded = [torch.cuda.Event() for _ in range(depth)]
        self._computed = [torch.cuda.Event() for _ in range(depth)]
        self._consumed = [torch.cuda.Event() for _ in range(depth)]
        self._ready = torch.cuda.Event()
        # A new playback graph gets a new compute stream. Keep its fixed buffers
        # out of the process-wide cache so closing the graph can return them.
        pool = torch.cuda.MemPool()
        with torch.cuda.use_mem_pool(pool, device=0), torch.cuda.stream(self._compute):
            rgb = dict(dtype=torch.float16, device="cuda:0")
            self._images = [torch.zeros((1, 3, ph, pw), **rgb) for _ in range(slots)]
            self._features = [torch.empty((1, 4, ph, pw), dtype=torch.float32, device="cuda:0")
                              for _ in range(slots)]
            self._outputs = [torch.empty((1, 3, ph, pw), **rgb) for _ in range(depth)]
            self._time = torch.empty((1, 1, 1, 1), dtype=torch.float32, device="cuda:0")
            self._enc_io = [_bind(self._encoder, {"image": image}, feature)
                            for image, feature in zip(self._images, self._features)]
            self._syn_io = {}
        self._pool = pool
        self._compute.synchronize()  # finish initial zero padding before any upload

    @cached_property
    def _host(self):
        return _HostStaging(len(self._images), self._h, self._w, self._images[0].shape[-1])

    def _binding(self, left, right, out):
        # At most 3 x 3 x 2 immutable bindings, including A/A and reverse pairs.
        key = left, right, out
        if key not in self._syn_io:
            feeds = dict(image0=self._images[left], image1=self._images[right],
                         feature0=self._features[left], feature1=self._features[right], timestep=self._time)
            self._syn_io[key] = _bind(self._synthesis, feeds, self._outputs[out])
        return self._syn_io[key]

    def submit(self, misses, left, right, t, out):
        if misses:
            with torch.cuda.stream(self._upload):
                for slot, pixels in misses:
                    dst = self._images[slot][0, :, :self._h]
                    if isinstance(pixels, CudaPixels):
                        self._upload.wait_stream(pixels.stream)
                        for target, plane in zip(dst[:, :, :self._w], pixels.data, strict=True):
                            target.copy_(plane.detach(), non_blocking=True)
                            # Protect Torch allocations even if their allocation
                            # stream differs from the caller's producer stream.
                            plane.record_stream(self._upload)
                    else:
                        copy_pixels(self._host.input_views[slot], pixels)
                        _copy_planes(dst, self._host.source[slot])
                self._uploaded[out].record()
            for _, pixels in misses:
                if isinstance(pixels, CudaPixels):
                    pixels.stream.wait_event(self._uploaded[out])
        indices = [slot for slot, _ in misses]
        if self._worker is None:
            self._run(indices, left, right, t, out)
        else:
            self._worker.submit(out, self._run, indices, left, right, t, out)

    def _run(self, indices, left, right, t, out):
        if indices:
            self._compute.wait_event(self._uploaded[out])
        with torch.cuda.stream(self._compute):
            for slot in indices:
                self._encoder.run_with_iobinding(self._enc_io[slot], self._options)
            # Write the scalar on the same stream as both consumers. A later
            # request cannot overwrite it while the preceding synthesis reads it.
            self._time.fill_(t)
            self._synthesis.run_with_iobinding(self._binding(left, right, out), self._options)
            self._computed[out].record()

    def done(self, slot):
        if self._worker is not None:
            return self._worker.done(slot)
        return self._computed[slot].query()

    def wait(self, slot):
        if self._worker is not None:
            self._worker.result(slot)
        self._computed[slot].synchronize()
        self._consumed[slot].synchronize()  # no-op before the first lease

    def borrow(self, slot, stream):
        if self._worker is not None:
            self._worker.result(slot)  # the worker must have recorded the event
        stream.wait_event(self._computed[slot])
        # The lease must be able to drop its storage without retaining a base
        # tensor through the caller's `with ... as view` variable.
        return self._outputs[slot][0, :, :self._h, :self._w].detach()

    def release(self, slot, stream):
        self._consumed[slot].record(stream)

    def collect(self, slot, out):
        # Only one Host caller is collecting at a time. Do not make future H2D
        # copies wait behind an enqueued D2H dependency at submission time.
        if self._worker is not None:
            self._worker.result(slot)
        with torch.cuda.stream(self._download):
            self._download.wait_event(self._computed[slot])
            _copy_planes(self._host.target, self._outputs[slot][0, :, :self._h])
            self._ready.record()
        self._ready.synchronize()
        copy_pixels(out, self._host.output_view)

    def close(self):
        if self._worker is not None:
            self._worker.close()
        self._upload.synchronize()
        self._compute.synchronize()
        self._download.synchronize()
        for event in self._consumed:
            event.synchronize()
        # Bindings borrow native sessions and raw tensor pointers. Destroy them
        # while both owners are still live, not in Python attribute teardown order.
        self._syn_io.clear()
        self._enc_io.clear()
        # Drop the tensors before the pool. A device_result lease keeps this
        # backend (and thus the pool) alive until its consumer has finished.
        self._images.clear()
        self._features.clear()
        self._outputs.clear()
        del self._time
