# SPDX-License-Identifier: MIT
"""Ordered Host snapshots and delivery. CPU runs both graphs using NumPy feed/fetch."""

import numpy as np

from ._backend import OrderedWorker
from ._pixels import copy_pixels


class HostBackend:
    def __init__(self, sessions, shape, slots, depth):
        self._encoder = sessions.encoder
        self._synthesis = sessions.synthesis
        _, h, w = shape
        pw, ph = sessions.info.padded_wh
        self._images = [np.zeros((1, 3, ph, pw), np.float16) for _ in range(slots)]
        self._visible = [image[0, :, :h, :w] for image in self._images]
        self._features = [None] * slots
        self._worker = OrderedWorker(depth)

    def submit(self, misses, left, right, t, out):
        for slot, pixels in misses:
            copy_pixels(self._visible[slot], pixels)
        indices = [slot for slot, _ in misses]  # don't retain caller-owned arrays
        self._worker.submit(out, self._run, indices, left, right, t)

    def _run(self, indices, left, right, t):
        for slot in indices:
            self._features[slot], = self._encoder.run(["feature"], {"image": self._images[slot]})
        pixels, = self._synthesis.run(["output"], {
            "image0": self._images[left], "image1": self._images[right],
            "feature0": self._features[left], "feature1": self._features[right],
            "timestep": np.full((1, 1, 1, 1), t, np.float32),
        })
        return pixels

    def done(self, slot):
        return self._worker.done(slot)

    def wait(self, slot):
        self._worker.result(slot)

    def collect(self, slot, out):
        _, h, w = self._visible[0].shape
        copy_pixels(out, self._worker.result(slot)[0, :, :h, :w])

    def close(self):
        self._worker.close()
