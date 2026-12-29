# SPDX-License-Identifier: MIT
"""Run from the repo root with unittest; set RSB_TEST_GPU=1 for the staged TensorRT build."""
import ctypes as C
from dataclasses import replace
import gc
import os
from pathlib import Path
import struct
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / package / "src")
                for package in ("core", "backend-tensorrt", "models/4.25", "models/4.25-scale8")]

import vapoursynth as vs
from rife_superboost import Model, interpolate
from rife_superboost.api import _frame_view, _ReadyFrames
from rife_superboost.errors import InferenceError, RifeError
from rife_superboost_model_425 import get_model
from rife_superboost_model_425_scale8 import get_model as get_scale8
from rife_superboost_tensorrt import TensorRT
from rife_superboost_tensorrt._cache import spatial_profile
from rife_superboost_tensorrt.synthfilter import Playback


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

    def reset(self):
        self.calls.clear()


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

    def test_ordinary_originals_do_not_wait_for_the_decoder(self):
        seen, session = [], Recorder()
        node = interpolate(clip(seen=seen), backend=session)
        self.assertEqual(node.get_frame(0).props["Index"], 0)
        self.assertEqual(seen, [0])
        self.assertEqual(session.calls, [])

    def test_synthfilter_flush_cancels_only_the_old_graph(self):
        source = clip()

        def tag(n, f):
            if n == 2:  # Placeholder returned by a flushing decoder.
                return f
            tagged = f.copy()
            tagged.props["AVSF_SourceFrameNb"] = n
            return tagged

        player, session = Playback(), Recorder()
        tagged = vs.core.std.ModifyFrame(source, source, tag)
        with patch("rife_superboost_tensorrt.synthfilter._prepare", return_value=session) as prepare:
            node = player.interpolate(tagged, backend=TensorRT(), model="test", source_tagged=True)
            node.get_frame(0)
            node.get_frame(3)  # Right input is a dummy.
            node.get_frame(7)  # A queued pair no longer destined for display.
            self.assertEqual(session.calls, [(0, 0.5, True, False)])
            del node
            gc.collect()
            node = player.interpolate(tagged, backend=TensorRT(), model="test", source_tagged=True)
            node.get_frame(7)
            self.assertEqual(session.calls, [(3, 0.5, True, False)])
            prepare.assert_called_once()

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


@unittest.skipUnless(os.environ.get("RSB_TEST_GPU") == "1", "requires staged binaries, 4.25/Scale8 assets and an NVIDIA GPU")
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

    def test_shared_plans_with_shape_local_graphs(self):
        model = get_scale8()
        cfg = self.config(precision="coarse012", cache_slots=3, cuda_graph=True).for_input(2)
        manifests = None
        sizes = []
        for w, h in ((194, 114), (385, 255), (194, 114)):
            worker = cfg.create_session(model, w, h)
            self.addCleanup(worker.close)
            info = worker.diagnostics
            paths = {k: v["manifest"] for k, v in info["engines"].items()}
            if manifests is not None:
                self.assertTrue(info["cache_hit"])
                self.assertEqual(paths, manifests)
            manifests = paths
            self.assertEqual(info["padded_wh"], [(d + 127) // 128 * 128 for d in (w, h)])
            self.assertEqual(info["identity"]["profile_wh"], spatial_profile(*info["padded_wh"]))
            src = vs.core.std.BlankClip(width=w, height=h, format=vs.RGBH, length=1).get_frame(0)
            dst = src.copy()
            worker.run(_frame_view(src), _frame_view(src), _frame_view(dst, True), 0.5)
            stats = worker.statistics()
            self.assertTrue(stats["cuda_graph"])
            self.assertLess(stats["context_device_bytes"], stats["context_max_device_bytes"])
            sizes.append(stats["context_device_bytes"])
            worker.close()
        self.assertLess(0, sizes[0])
        self.assertLess(sizes[0], sizes[1])
        self.assertEqual(sizes[0], sizes[2])

    def test_coarse012_playback_and_precision_boundaries(self):
        model = get_scale8()
        config = self.config(precision="coarse012", cache_slots=3, cuda_graph=True)
        with self.assertRaisesRegex(RifeError, "coarse012"):
            config.create_session(self.model, 194, 114)
        with self.assertRaisesRegex(RifeError, "fused=True"):
            replace(config, fused=False).create_session(model, 194, 114)
        for fmt, storage in ((vs.RGBH, "fp16"), (vs.RGBS, "fp32")):
            with self.subTest(storage=storage):
                layout = model.for_backend("coarse012", storage)
                self.assertEqual(layout.asset("encoder"), model.for_backend("fp32", storage).asset("encoder"))
                self.assertNotEqual(layout.asset("synthesis"), model.for_backend("fp16", storage).asset("synthesis"))
                with self.assertRaisesRegex(RifeError, "fp32 encoder features"):
                    replace(layout, feature_precision="fp16").verify()
                src = clip(fmt)
                worker = config.for_input(src.format.bytes_per_sample).create_session(model, src.width, src.height)
                self.addCleanup(worker.close)
                info = worker.diagnostics
                self.assertEqual((info["precision"], info["graph_io_storage"], info["feature_storage"]),
                                 ("coarse012", storage, "fp32"))
                self.assertEqual(info["engines"]["encoder"]["identity"]["build"]["precision"], "fp32")
                self.assertTrue(worker.lookahead)
                frames = [src.get_frame(i) for i in range(7)]
                out = frames[0].copy()
                for i in range(5):
                    a, b, c = frames[i:i + 3]
                    worker.run_ahead(_frame_view(a), _frame_view(b), _frame_view(out, True), _frame_view(c), i)
                self.assertGreater(worker.statistics()["prefetch_hits"], 0)
                expected = pixels(out)
                worker.reset()
                worker.run(_frame_view(a), _frame_view(b), _frame_view(out, True), 0.5, frame_ids=(4, 5))
                self.assertEqual(pixels(out), expected)
                self.assertNotEqual(pixels(out), pixels(b))
                worker.close()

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

    def test_player_preroll_and_seek_with_reused_frame_numbers(self):
        config = self.config(cache_slots=3, cuda_graph=True)
        probe, player = Playback(), Playback()
        with patch("rife_superboost_tensorrt.synthfilter.resolve_model", return_value=self.model) as resolve:
            probe.prime(config, "4.25", 194, 114, 2)
            worker = probe._worker
            self.addCleanup(worker.close)
            self.assertEqual(worker.statistics()["synthesis_graphs"], 3)
            seen = []
            src = clip(seen=seen)
            node = player.interpolate(src, backend=config, model="4.25")
            self.assertIs(player._worker, worker)
            self.assertIsNone(probe._worker)
            self.assertEqual(seen, [])  # No decoder pull while the script is loading.
            warm = worker.statistics()["requests"]
            self.assertEqual(node.get_frame(0).props["Index"], 0)
            self.assertEqual(set(seen), {0, 1})
            self.assertEqual(worker.statistics()["requests"], warm + 1)
            midpoint = pixels(node.get_frame(1))
            self.assertEqual(worker.statistics()["requests"], warm + 1)
            del node
            gc.collect()

            reversed_src = src[::-1]
            node = player.interpolate(reversed_src, backend=config, model="4.25")
            self.assertIs(player._worker, worker)
            self.assertEqual(node.get_frame(0).props["Index"], 15)
            expected = interpolate(reversed_src, model=self.model, backend=config)
            self.assertEqual(pixels(node.get_frame(1)), pixels(expected.get_frame(1)))
            self.assertNotEqual(midpoint, pixels(node.get_frame(1)))
            probe.prime(config, "4.25", 194, 114, 2)  # stop-time auxiliary evaluation
            resolve.assert_called_once()

            # An output still in use by a draining script cannot be recycled.
            other = player.interpolate(src, backend=config, model="4.25")
            self.assertIsNot(player._worker, worker)
            self.addCleanup(player._worker.close)
            self.assertEqual(pixels(other.get_frame(1)), midpoint)
            self.assertEqual(pixels(node.get_frame(3)), pixels(expected.get_frame(3)))


if __name__ == "__main__":
    unittest.main()
