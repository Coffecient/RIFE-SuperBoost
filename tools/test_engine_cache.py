# SPDX-License-Identifier: MIT
"""Profile selection and cache integrity without a GPU or a VapourSynth runtime."""

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages" / p / "src") for p in ("core", "backend-tensorrt")]

from rife_superboost.models import Model, file_digest
from rife_superboost_tensorrt import _cache, _loader
from rife_superboost_tensorrt._cache import spatial_profile
from rife_superboost_tensorrt._progress import BuildFeedback
from rife_superboost.errors import VersionConflictError


class SpatialProfileTests(unittest.TestCase):
    def test_shared_video_range(self):
        video = spatial_profile(1920, 1152)
        self.assertEqual(video, {"min": [128, 128], "opt": [2560, 1536], "max": [3840, 2176]})
        for size in ((128, 128), (1280, 768), (1920, 896), (2560, 1536), (3456, 1536), (3840, 2176)):
            self.assertEqual(spatial_profile(*size), video)
        self.assertNotEqual(spatial_profile(3968, 2176), video)
        self.assertNotEqual(spatial_profile(2176, 2304), video)
        self.assertEqual(spatial_profile(1536, 2560), spatial_profile(2176, 3840))

    def test_profile_coverage(self):
        for w in range(128, 8193, 128):
            for h in range(128, 8193, 128):
                p = spatial_profile(w, h)
                self.assertNotEqual(p["min"], p["max"])
                for lo, value, opt, hi in zip(p["min"], (w, h), p["opt"], p["max"]):
                    self.assertTrue(128 <= lo <= value <= hi <= 8192 and lo <= opt <= hi)
                    self.assertTrue(lo % 128 == opt % 128 == hi % 128 == 0)
        for bad in ((0, 128), (128, 8320), (256, 130)):
            with self.assertRaises(ValueError):
                spatial_profile(*bad)


class EngineCacheTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "nvinfer_builder_resource_sm89_10.dll").touch()
        (self.root / "rsb_progress.exe").touch()
        self.native = SimpleNamespace(
            folder=self.root, runtime_dir=self.root, builder=self.root / "builder.exe", identity={},
            device=lambda ordinal: {"compute_capability": [8, 9], "uuid": "test"},
        )
        graph = self.root / "graph.onnx"
        graph.write_bytes(b"mock graph")
        self.model = Model("unit", graph, file_digest(graph))

    def build(self, command, **kwargs):
        Path(command[command.index("--engine") + 1]).write_bytes(b"plan")
        Path(command[command.index("--timing") + 1]).write_bytes(b"timing")
        result = {"device": {"tensorrt_path": str(self.root / "nvinfer_10.dll")}}
        kwargs["stdout"].write(json.dumps(result).encode())
        return SimpleNamespace(returncode=0)

    def test_warm_hit_checks_each_file_once_and_corruption_rebuilds(self):
        def get(width, height):
            return _cache.ensure_engine(self.native, self.model, width, height, 0, 512, self.root, 10)

        with patch.object(_cache.subprocess, "run", side_effect=self.build) as builder:
            path, cold = get(1920, 1080)
            self.assertFalse(cold["cache_hit"])
            with patch.object(_cache, "file_digest", wraps=file_digest) as digest:
                same, warm = get(2560, 1440)
            self.assertEqual(path, same)
            self.assertTrue(warm["cache_hit"])
            self.assertCountEqual([call.args[0].name for call in digest.call_args_list], ["model.engine", "timing.cache"])
            path.write_bytes(b"broken")
            _, repaired = get(1920, 800)
            self.assertFalse(repaired["cache_hit"])
            self.assertEqual(path.read_bytes(), b"plan")
            self.assertEqual(builder.call_count, 2)

    def test_observer_starts_once_with_the_first_real_status(self):
        with patch("subprocess.Popen") as launch, patch("os.replace", wraps=_cache.os.replace) as publish:
            with BuildFeedback(self.native, self.root, "session", True, False) as feedback:
                self.assertFalse(feedback.path.exists())
                feedback.set_stage(1, 2)
                feedback.begin("encoder")
                self.assertEqual(publish.call_count, 1)
                self.assertIn("[1/2] encoder", feedback.path.read_text())
                feedback.set_stage(2, 2)
                feedback.begin("synthesis")
            self.assertIn("[2/2] synthesis", feedback.path.read_text())
            launch.assert_called_once()

    def test_native_reuse_rechecks_binary(self):
        binary = self.root / "rsb_runtime.dll"
        binary.write_bytes(b"initial")
        self.native.binary = binary
        self.native.identity["runtime_sha256"] = file_digest(binary)
        with patch.object(_loader, "_loaded", {}), patch.object(_loader, "Native", return_value=self.native) as load:
            self.assertIs(_loader.load_native(self.root), self.native)
            binary.write_bytes(b"changed")
            with self.assertRaises(VersionConflictError):
                _loader.load_native(self.root)
            load.assert_called_once()


if __name__ == "__main__":
    unittest.main()
