# SPDX-License-Identifier: MIT
"""Exercise the staged builder after build-native.ps1; only the probe test needs a GPU."""

import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BUILDER = ROOT / "packages/backend-tensorrt/src/rife_superboost_tensorrt/_native/rsb_builder.exe"
SDK = Path(os.environ.get("TENSORRT_ROOT", ROOT / ".dep/tensorrt/cu13/TensorRT-10.16.1.11"))
RUNTIME = (SDK / "bin").resolve()
COMMON = ["--device", "0", "--runtime-dir", str(RUNTIME)]
BOUNDS = {"min-width": "128", "min-height": "256", "max-width": "512", "max-height": "640"}


def build_args(**overrides):
    # A real file satisfies the path check; invalid options must fail before ONNX parsing.
    options = {"onnx": str(Path(__file__).resolve()), "engine": "out.engine", "timing": "timing.cache",
               "width": "256", "height": "384", "alignment": "128", "role": "encoder", "channels": "4",
               "workspace-mib": "512", "precision": "fp16", **overrides}
    return [arg for name, text in options.items() for arg in ("--" + name, text)]


class BuilderCliTests(unittest.TestCase):
    def invoke(self, *args):
        env = dict(os.environ, PATH=os.pathsep.join((str(RUNTIME), os.environ["PATH"])))
        with tempfile.TemporaryDirectory() as folder:
            return subprocess.run([BUILDER, *args], cwd=folder, env=env, capture_output=True,
                                  encoding="utf-8", timeout=30)

    def assert_rejected(self, *args, diagnostic):
        result = self.invoke(*COMMON, *args)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn(diagnostic, result.stderr)

    def test_help(self):
        result = self.invoke("--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        for name in ("--probe", "--onnx", "--feature-precision", *("--" + key for key in BOUNDS)):
            self.assertIn(name, result.stdout)

    def test_probe(self):
        for args in (["--probe"], ["--probe", "1"]):
            with self.subTest(args=args):
                result = self.invoke(*COMMON, *args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(Path(json.loads(result.stdout)["tensorrt_path"]).resolve(), RUNTIME / "nvinfer_10.dll")

    def test_modes_and_duplicates(self):
        self.assert_rejected(diagnostic="--onnx")
        self.assert_rejected("--probe", "--width", "128", diagnostic="--probe")
        self.assert_rejected("--probe", "--probe", diagnostic="--probe")
        self.assert_rejected("--probe", "--device", "0", diagnostic="--device")
        self.assert_rejected("--probe", "--unknown", diagnostic="--unknown")

    def test_build_validation(self):
        for key, value in (("alignment", ""), ("alignment", "96"), ("width", "129"), ("height", "8193"),
                           ("channels", "8"), ("workspace-mib", "63"), ("role", "unknown"), ("precision", "fp64"),
                           ("io-precision", "invalid"), ("feature-precision", "invalid"),
                           ("onnx", "不存在的模型 🎬.onnx")):
            with self.subTest(key=key, value=value):
                self.assert_rejected(*build_args(**{key: value}), diagnostic=value if key == "onnx" else "--" + key)

    def test_profile_bounds(self):
        for missing in BOUNDS:
            with self.subTest(missing=missing):
                partial = {k: v for k, v in BOUNDS.items() if k != missing}
                self.assert_rejected(*build_args(**partial), diagnostic="Supply all four bounds")
        for key, value in (("min-width", "0"), ("min-height", "64"), ("max-height", "8193"),
                           ("min-width", "129"), ("max-height", "641"), ("alignment", "64"),
                           ("min-width", "384"), ("min-height", "512"),
                           ("max-width", "128"), ("max-height", "256")):
            with self.subTest(key=key, value=value):
                self.assert_rejected(*build_args(**{**BOUNDS, key: value}), diagnostic="--" + key)

        # A valid spatial profile must reach the later channel check, without initializing CUDA.
        for width, height in (("128", "256"), ("256", "384"), ("512", "640")):
            with self.subTest(width=width, height=height):
                args = build_args(width=width, height=height, channels="8", **BOUNDS)
                self.assert_rejected(*args, diagnostic="--channels")


if __name__ == "__main__":
    unittest.main()
