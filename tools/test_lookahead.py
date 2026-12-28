# SPDX-License-Identifier: MIT
"""Run from the repo root with unittest; set RSB_TEST_GPU=1 for the staged TensorRT build."""
import ctypes as C
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / package / "src")
                for package in ("core", "backend-tensorrt", "models/4.25")]

import vapoursynth as vs
from rife_superboost import Model, interpolate
from rife_superboost.api import _frame_view, _ReadyFrames
from rife_superboost.errors import InferenceError
from rife_superboost_model_425 import get_model
from rife_superboost_tensorrt import TensorRT


def clip(fmt=vs.RGBH, seen=None):
    blank = vs.core.std.BlankClip(width=194, height=114, format=fmt, length=16, fpsnum=24, fpsden=1)

    def supply(n, f):
        if seen is not None:
            seen.append(n)
        dst = f.copy()
        dst.props["Index"] = n
        dst.props["Skip"] = int(n in (4, 10))
        for c in range(3):
            row = struct.pack("<e" if fmt == vs.RGBH else "<f", (3 * n + c) / 64) * dst.width
            address = dst.get_write_ptr(c).value
            for y in range(dst.height):
                C.memmove(address + y * dst.get_stride(c), row, len(row))
        return dst

    return vs.core.std.ModifyFrame(blank, blank, supply)


def pixels(frame):
    """Ignore row padding when checking the visible output bit for bit."""
    return b"".join(C.string_at(frame.get_read_ptr(c).value + y * frame.get_stride(c),
                               frame.width * frame.format.bytes_per_sample)
                    for c in range(3) for y in range(frame.height))


class Recorder:
    """Session without CUDA. The output starts as a copy of the left frame."""
    lookahead = True

    def __init__(self):
        self.calls = []

    def create_session(self, model, width, height):
        return self

    def run(self, left, right, output, timestep, *, frame_ids, enabled):
        self.calls.append((frame_ids[0], timestep, enabled, False))

    def run_ahead(self, left, right, output, following, source):
        self.calls.append((source, 0.5, True, True))

    def offer_frame(self, n, view):
        pass

    def close(self):
        pass


class SchedulingTests(unittest.TestCase):
    def setUp(self):
        # The recorder doesn't need installed model assets.
        resolve = patch("rife_superboost.api.resolve_model", return_value=Model("test"))
        resolve.start()
        self.addCleanup(resolve.stop)

    def test_ready_only(self):
        offers = []
        ready = _ReadyFrames(lambda n, view: offers.append((n, view.width)))
        f = clip().get_frame(0)
        self.assertIsNone(ready.watch(3))
        ready.observe(2, f)
        ready.observe(3, f)
        ready.stop()
        ready.observe(4, f)
        self.assertEqual(offers, [(3, 194)])
        self.assertIs(ready.watch(4), f)
        for i in range(5, 10):
            ready.observe(i, f)
        self.assertIsNone(ready.watch(4))

    def test_no_extra_source_dependency_and_skip_boundaries(self):
        seen, session = [], Recorder()
        node = interpolate(clip(seen=seen), backend=session, skip_prop="Skip")
        for i in (0, 1):
            node.get_frame(2 * i + 1)
            self.assertLessEqual(max(seen), i + 1)
        for i in (2, 3, 4, 5, 6, 7, 13, 14, 15):
            f = node.get_frame(2 * i + 1)
            self.assertEqual(f.props["Index"], i)
            self.assertEqual((f.props["_DurationNum"], f.props["_DurationDen"]), (1, 48))
        self.assertEqual([i for i, _, _, ahead in session.calls if ahead], [1, 2, 6, 7])
        self.assertEqual([i for i, _, enabled, _ in session.calls if not enabled], [4])
        self.assertNotIn(15, [call[0] for call in session.calls])

    def test_non_midpoints_and_legacy_session(self):
        for factor in (2, 3, 4):
            session = Recorder()
            if factor == 2:
                session.lookahead = False
            output = interpolate(clip(), backend=session, factor=factor)
            for i in range(4 * factor):
                output.get_frame(i)
            self.assertEqual(session.calls, [(i, j / factor, True, False)
                                             for i in range(4) for j in range(1, factor)])


@unittest.skipUnless(os.environ.get("RSB_TEST_GPU") == "1", "requires staged binaries, 4.25 assets and an NVIDIA GPU")
class NativeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = get_model()

    def config(self, **options):
        sdk = Path(os.environ.get("TENSORRT_ROOT", ROOT / ".dep/tensorrt/cu13/TensorRT-10.16.1.11"))
        return TensorRT(runtime_dir=sdk / "bin", cache_dir=ROOT / "build/lookahead-check/engines",
                        build_feedback="log", **options)

    def session(self, fmt, **options):
        cfg = self.config(**options).for_input(2 if fmt == vs.RGBH else 4)
        worker = cfg.create_session(self.model, 194, 114)
        self.addCleanup(worker.close)
        return worker

    def test_direct_and_speculative_results(self):
        for fmt, graph in ((vs.RGBH, True), (vs.RGBS, False)):
            with self.subTest(format=fmt, graph=graph):
                src = clip(fmt)
                frames = [src.get_frame(i) for i in range(src.num_frames)]
                run = self.session(fmt, cache_slots=3, cuda_graph=graph)
                oracle = self.session(fmt, cache_slots=2, cuda_graph=graph)
                self.assertTrue(run.lookahead)
                self.assertFalse(oracle.lookahead)

                def check(i, ahead=False, t=0.5, enabled=True):
                    a, b = frames[i:i + 2]
                    actual, expected = a.copy(), a.copy()
                    ab = _frame_view(a), _frame_view(b)
                    oracle.run(*ab, _frame_view(expected, True), t, frame_ids=(i, i + 1), enabled=enabled)
                    if ahead:
                        run.run_ahead(*ab, _frame_view(actual, True), _frame_view(frames[i + 2]), i)
                    else:
                        run.run(*ab, _frame_view(actual, True), t, frame_ids=(i, i + 1), enabled=enabled)
                    self.assertEqual(pixels(actual), pixels(expected))

                for i in range(10):
                    check(i, ahead=True)
                stats = run.statistics()
                self.assertEqual(stats["prefetch_pending"], 1)
                self.assertGreater(stats["prefetch_hits"], 0)
                self.assertEqual(stats["encodes"], 12)  # one shared B, not two independent caches
                check(10, t=0.25)  # same IDs must not reuse a midpoint at a different phase
                self.assertEqual(run.statistics()["prefetch_discards"], 1)
                check(11, ahead=True)
                check(12, enabled=False)
                self.assertEqual(run.statistics()["prefetch_pending"], 0)
                check(13, ahead=True)
                check(1)  # seek
                check(2, ahead=True)
                run.reset()
                self.assertEqual(run.statistics()["prefetch_pending"], 0)
                frames.reverse()
                oracle.reset()
                for i in range(9):
                    check(i, ahead=True)
                self.assertEqual(run.statistics()["prefetch_pending"], 1)
                run.close()
                run.close()
                with self.assertRaises(InferenceError):
                    run.statistics()

    def test_parallel_vs_pulls_and_fallback(self):
        src = clip()
        cfg = self.config(cache_slots=3, cuda_graph=True)
        result = interpolate(src, model=self.model, backend=cfg, skip_prop="Skip")
        fallback = self.config(cache_slots=3, lookahead=False, cuda_graph=True)
        expected = interpolate(src, model=self.model, backend=fallback, skip_prop="Skip")
        order = [1, 3, 7, 5, 9, 11, 13, 17, 27, 29, 31, 30, 1, 3, 0, 21, 19]
        pending = [result.get_frame_async(i) for i in order]
        for i, future in zip(order, pending):
            actual = future.result(timeout=30)
            self.assertEqual(actual.props["Index"], i // 2)
            self.assertEqual(pixels(actual), pixels(expected.get_frame(i)))
        self.assertFalse(self.session(vs.RGBH, encoding_cache=False).lookahead)
        self.assertFalse(self.session(vs.RGBH, lookahead=False).lookahead)

    def test_budget_limits_and_stale_offers(self):
        # Padded 256 x 128 RGBH + four FP16 feature channels: two slots fit 1 MiB.
        limited = self.session(vs.RGBH, cache_slots=4, frame_cache_mib=1)
        self.assertEqual(limited.statistics()["slots"], 2)
        self.assertFalse(limited.lookahead)
        session = self.session(vs.RGBH, cache_slots=3)
        src = clip()
        a, b, c = [src.get_frame(i) for i in range(3)]
        dst = a.copy()
        session.offer_frame(2, _frame_view(c))  # before the window
        session.run_ahead(_frame_view(a), _frame_view(b), _frame_view(dst, True), None, 0)
        session.offer_frame(2, _frame_view(c))  # after the window
        self.assertEqual(session.statistics()["prefetched"], 0)
        session.close()
        session.offer_frame(2, _frame_view(c))  # late observer during teardown


if __name__ == "__main__":
    unittest.main()
