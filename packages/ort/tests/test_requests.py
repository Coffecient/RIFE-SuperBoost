# SPDX-License-Identifier: MIT
"""Run the same Host contract with tiny NumPy sessions and, when present, the real export."""

from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

from rife_superboost_ort import Frame, Interpolator


STANDARD = Path(__file__).resolve().parents[3] / "build/ort/4.25-scale8"
H, W = 73, 113


class RequestContract:
    @classmethod
    def setUpClass(cls):
        y, x = np.mgrid[:H, :W]
        rgb = np.stack((np.sin(x / 9), np.cos(y / 7), np.sin((x + y) / 13)))
        cls.images = [np.roll(rgb * .4 + .5, i * 5, axis=2).astype(np.float16) for i in range(4)]

    def setUp(self):
        self.rsb = self.enterContext(Interpolator(STANDARD, width=W, height=H, backend="standard"))
        self.a, self.b, self.c = (Frame(("clip", i), self.images[i]) for i in range(3))

    def check(self, actual, left, right, t):
        self.assertEqual(actual.dtype, np.float16)
        self.assertTrue(np.isfinite(actual).all())
        expected = self.reference(left, right, t)
        np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

    def test_three_frames(self):
        early = self.rsb.interpolate(self.a, self.b, .25)
        late = self.rsb.submit(self.a, self.b, .75)
        mid = self.rsb.submit(self.b, self.c, .5)
        self.check(late.result(), 0, 1, .75)
        self.check(mid.result(), 1, 2, .5)
        self.check(early, 0, 1, .25)  # still caller-owned after internal output reuse
        stats = self.rsb.stats
        self.assertEqual((stats.encodes, stats.syntheses, stats.hits), (3, 3, 3))

    def test_same_pair_reverse_retirement_and_host_ownership(self):
        storage = np.full((3, H, W + 7), -1, np.float16)
        view = storage[:, :, :W]
        view[:] = self.images[0]
        early = self.rsb.submit(Frame(("clip", 0), view), self.b, .25)
        view.fill(0)  # the producer may immediately recycle this pitched input
        late = self.rsb.submit(self.a, self.b, .75)
        with self.assertRaises(BufferError):
            self.rsb.submit(self.b, self.c, .5)
        self.assertIs(late.result(out=view), view)
        self.check(view, 0, 1, .75)
        self.assertTrue((storage[:, :, W:] == -1).all())
        self.assertTrue(early.done())  # same compute queue, later request already retired
        self.check(early.result(), 0, 1, .25)
        self.assertEqual((self.rsb.stats.encodes, self.rsb.stats.syntheses), (2, 2))
        with self.assertRaises(RuntimeError):
            late.result()
        with self.assertRaises(RuntimeError):
            early.discard()

    def test_disjoint_pairs_seek_and_same_endpoints(self):
        first = self.rsb.submit(self.a, self.b, .25)
        # Same frame numbers, different source. Four inputs must fit by retiring reads,
        # without losing the earlier unclaimed output or reusing features across sources.
        c, d = (Frame(("other", i), self.images[i + 2]) for i in range(2))
        second = self.rsb.submit(c, d, .5)
        self.check(second.result(), 2, 3, .5)
        self.check(first.result(), 0, 1, .25)
        self.assertEqual(self.rsb.stats.encodes, 4)
        seek = Frame(("other", 900), self.images[1])
        self.check(self.rsb.interpolate(seek, seek, .5), 1, 1, .5)
        self.assertEqual(self.rsb.stats.encodes, 5)
        self.check(self.rsb.interpolate(seek, c, .75), 1, 2, .75)

    def test_discard_and_close(self):
        discarded = self.rsb.submit(self.a, self.b, .25)
        pending = self.rsb.submit(self.a, self.b, .75)
        discarded.discard()
        with self.assertRaises(RuntimeError):
            discarded.result()
        self.check(self.rsb.interpolate(self.b, self.c, .5), 1, 2, .5)
        self.rsb.close()
        with self.assertRaises(RuntimeError):
            pending.result()
        with self.assertRaises(RuntimeError):
            self.rsb.submit(self.a, self.b, .5)

    def test_missing_left_cannot_evict_the_requested_right(self):
        self.rsb.submit(self.a, self.b).discard()
        self.rsb.submit(self.b, self.c).discard()
        # A is the oldest of three resident frames. Pin it before looking up D.
        d = Frame(("clip", 3), self.images[3])
        self.check(self.rsb.interpolate(d, self.a), 3, 0, .5)
        self.assertEqual(self.rsb.stats.encodes, 4)

    def test_failed_work_is_never_reused(self):
        with patch.object(self.rsb._backend._encoder, "run", side_effect=RuntimeError("encoder failure")):
            first = self.rsb.submit(self.a, self.b, .25)
            second = self.rsb.submit(self.a, self.b, .75)
            with self.assertRaisesRegex(RuntimeError, "encoder failure"):
                first.result()
            with self.assertRaises(RuntimeError):
                second.result()
            with self.assertRaises(RuntimeError):
                self.rsb.submit(self.b, self.c)

    def test_invalid_arguments_do_not_consume_slots(self):
        invalid = (TypeError, ValueError)
        for t in (0, 1, -.25, 1 - 1e-10, float("inf"), float("nan")):
            with self.subTest(t=t), self.assertRaises(invalid):
                self.rsb.submit(self.a, self.b, t)
        image = self.images[0]
        wrong = (image.astype(np.float32), image[:, :-1, :])
        for key, pixels in (([], image), ("dtype", wrong[0]), ("shape", wrong[1])):
            with self.subTest(key=key), self.assertRaises(invalid):
                self.rsb.submit(Frame(key, pixels), self.b, .5)
        self.assertEqual((self.rsb.stats.encodes, self.rsb.stats.syntheses), (0, 0))
        request = self.rsb.submit(self.a, self.b, .25)
        readonly = image.view()
        readonly.flags.writeable = False
        for out in (*wrong, readonly):
            with self.assertRaises(invalid):
                request.result(out)
        self.check(request.result(), 0, 1, .25)


class ArraySession:
    """Only replace inference. Real CPU staging, worker, futures and slot reuse stay in play."""

    def __init__(self):
        self.calls = 0

    def run(self, names, feeds):
        self.calls += 1
        if names == ["feature"]:
            image = feeds["image"]
            return [np.concatenate((image, image[:, :1]), axis=1).astype(np.float32)]
        # Both raw pixels and cached features contribute, so stale data in either is observable.
        a = (feeds["image0"] + feeds["feature0"][:, :3]) * .5
        b = (feeds["image1"] + feeds["feature1"][:, :3]) * .5
        t = feeds["timestep"]
        return [((1 - t) * a + t * b).astype(np.float16)]


class OfflineRequestTests(RequestContract, unittest.TestCase):
    def setUp(self):
        info = SimpleNamespace(padded_wh=(128, 128), variant="standard", execution="cpu")
        self.sessions = SimpleNamespace(encoder=ArraySession(), synthesis=ArraySession(), info=info, stream=None)
        with patch("rife_superboost_ort._runtime.interpolator.open_sessions", return_value=self.sessions):
            super().setUp()

    def reference(self, left, right, t):
        a, b = (self.images[i].astype(np.float32) for i in (left, right))
        return ((1 - t) * a + t * b).astype(np.float16)

    def test_wait_for_last_reader_before_overwriting_input(self):
        first = self.rsb.submit(self.a, self.b, .25)
        last = self.rsb.submit(self.a, self.b, .75)
        first.discard()
        # C and D need one of A/B's slots. Observe the fence at the upload boundary,
        # independent of how fast the CPU worker happens to run.
        backend = self.rsb._backend
        submit = backend.submit

        def checked_submit(*args):
            wait.assert_called_once_with(last._slot)
            self.assertTrue(last.done())
            return submit(*args)

        with (patch.object(backend, "wait", wraps=backend.wait) as wait,
              patch.object(backend, "submit", side_effect=checked_submit)):
            other = self.rsb.submit(self.c, Frame(("clip", 3), self.images[3]))
        self.check(other.result(), 2, 3, .5)
        self.check(last.result(), 0, 1, .75)
        self.assertEqual((self.sessions.encoder.calls, self.sessions.synthesis.calls), (4, 3))


@unittest.skipUnless((STANDARD / "export.json").is_file(), "requires the standard Scale8 export")
class RequestTests(RequestContract, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
        cls.encoder, cls.synthesis = (
            ort.InferenceSession(str(STANDARD / f"{role}.onnx"), options, providers=["CPUExecutionProvider"])
            for role in ("encoder", "synthesis")
        )
        cls.expected = {}

    def reference(self, left, right, t):
        # Cache only completed references; each distinct request re-encodes both endpoints.
        key = left, right, t
        if key not in self.expected:
            feeds = {"timestep": np.full((1, 1, 1, 1), t, np.float32)}
            for side, index in enumerate((left, right)):
                image = np.zeros((1, 3, 128, 128), np.float16)
                image[0, :, :H, :W] = self.images[index]
                feeds[f"image{side}"] = image
                feeds[f"feature{side}"], = self.encoder.run(["feature"], {"image": image})
            output, = self.synthesis.run(["output"], feeds)
            self.expected[key] = output[0, :, :H, :W]
        return self.expected[key]
