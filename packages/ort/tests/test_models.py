# SPDX-License-Identifier: MIT
"""Check the two graph contracts without requiring an exporter, CUDA, or TensorRT."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from rife_superboost_ort._runtime.models import SCALE8, SUPPORTED, load_graphs
from rife_superboost_ort._runtime.sessions import CPU, CUDA, TRT, open_sessions


STANDARD = Path(__file__).resolve().parents[3] / "build/ort/4.25-scale8"


def export(folder, source=None, *, spec=SCALE8):
    """Only the manifest reader sees these bytes; never pass them to ORT."""
    folder.mkdir()
    graphs = {}
    for role, fp32, fp16 in (("encoder", 4, 0), ("synthesis", 33, 22)):
        data = b"fused" if source and role == "synthesis" else role.encode()
        path = folder / f"{role}.onnx"
        path.write_bytes(data)
        graphs[role] = dict(file=path.name, sha256=hashlib.sha256(data).hexdigest(),
                            conv_fp32=fp32, conv_fp16=fp16, operators={"Conv": fp32 + fp16})
    profile = dict(id=spec.model_id, base_model=spec.base_model, stage_scale_denominators=list(spec.scales),
                   alignment=128, padding="right-bottom-zero", geometry="fp32", weights="unchanged")
    manifest = dict(project="RIFE-SuperBoost", model_id=profile["id"], profile=profile, precision="coarse012",
                    geometry="fp32", scales=json.dumps(spec.scales), graphs=graphs,
                    checkpoint_sha256=hashlib.sha256(spec.base_model.encode()).hexdigest())
    ops = graphs["synthesis"]["operators"]
    if source:
        manifest["triton"] = dict(source_sha256=source.synthesis_sha256, domain="trt.plugins",
                                  scales=list(spec.scales[-2:]), planar=False, packed_format="HWC8",
                                  extra_plugins=list(spec.extra_plugins))
        ops.update(spec.fusions)
    else:
        ops["GridSample"] = 5
    (folder / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class ModelTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.standard = Path(tmp.name) / "standard"
        self.m4 = Path(tmp.name) / "m4"
        export(self.standard)
        self.source = load_graphs(self.standard)
        self.derived = export(self.m4, self.source)

    def test_valid_pair(self):
        full = load_graphs(self.m4, self.source)
        self.assertEqual((self.source.variant, full.variant), ("standard", "trt-fused"))
        self.assertEqual(full.encoder_sha256, self.source.encoder_sha256)
        self.assertEqual(full.synthesis_sha256, hashlib.sha256(b"fused").hexdigest())
        self.assertNotEqual(full.synthesis_sha256, self.source.synthesis_sha256)

    def test_all_coarse012_profiles_and_partitions(self):
        for model_id, base, scales, coarse in (
            ("4.25-scale8", "4.25", (8, 8, 4, 2, 1), ("CoarseWarp88", "CoarseWarp84")),
            ("4.26-scale8", "4.26", (8, 8, 4, 2, 1), ("CoarseWarp88", "CoarseWarp84")),
            ("4.25", "4.25", (16, 8, 4, 2, 1), ("CoarseWarp", "CoarseWarp84")),
            ("4.26", "4.26", (16, 8, 4, 2, 1), ("CoarseWarp", "CoarseWarp84")),
            ("4.25-lite", "4.25-lite", (32, 16, 8, 4, 1), ("CoarseWarp", "CoarseWarp")),
        ):
            with self.subTest(model=model_id):
                spec = SUPPORTED[model_id, "coarse012"]
                self.assertEqual((spec.base_model, spec.scales, spec.alignment), (base, scales, 128))
                plugins = Counter((*coarse, "StagePack", "WarpBlend", "FlowWarpPack", "FlowWarpPack"))
                self.assertEqual(spec.fusions, dict(plugins))
                standard = self.standard.parent / model_id
                fused = standard / "trt"
                export(standard, spec=spec)
                source = load_graphs(standard)
                export(fused, source, spec=spec)
                full = load_graphs(fused, source)
                self.assertEqual(full.spec, spec)
                full.check_partition("encoder", Counter(Conv=4))
                full.check_partition("synthesis", plugins + Counter(Conv=55))
                foreign = "CoarseWarp" if "CoarseWarp88" in plugins else "CoarseWarp88"
                for unexpected in (foreign, "GridSample"):
                    with self.assertRaises(RuntimeError):
                        full.check_partition("synthesis", plugins + Counter({"Conv": 55, unexpected: 1}))
                with self.assertRaises(RuntimeError):
                    full.check_partition("synthesis", plugins + Counter(Conv=54))

    def test_lite_rejects_scale8_refinement(self):
        spec = SUPPORTED["4.25-lite", "coarse012"]
        folder = self.standard.parent / spec.model_id
        export(folder, spec=spec)
        source = load_graphs(folder)
        fused = folder / "trt"
        manifest = export(fused, source, spec=spec)
        manifest["triton"]["scales"] = [2, 1]
        (fused / "export.json").write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "six TensorRT fusions"):
            load_graphs(fused, source)

    def test_wrong_model_never_loads_plugin_or_changes_fallback_model(self):
        # The fake files deliberately share the same hashes. One profile shares
        # the scales, the other the checkpoint, but neither belongs to this source.
        for model_id in ("4.26-scale8", "4.25", "4.25-lite"):
            with self.subTest(model=model_id):
                other = self.standard.parent / model_id
                export(other, spec=SUPPORTED[model_id, "coarse012"])
                with (patch("onnxruntime.get_available_providers", return_value=[CPU, CUDA, TRT]),
                      patch("onnxruntime.__version__", "1.26.0"),
                      patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0"),
                      patch("ctypes.CDLL") as load_dll,
                      patch("rife_superboost_ort._runtime.sessions._session") as create):
                    with self.assertRaisesRegex(RuntimeError, "not derived"):
                        open_sessions(other, 128, 128, backend="tensorrt", acceleration=self.m4)
                    create.assert_not_called()
                    info = open_sessions(other, 128, 128, acceleration=self.m4).info
                    load_dll.assert_not_called()
                self.assertEqual((info.model_id, info.provider, info.graph_variant), (model_id, CPU, "standard"))
                self.assertIn("not derived", info.fallback_reason)

    def test_reject_foreign_plugin_even_if_expected_counts_match(self):
        for directory, source, role in ((self.standard, None, "encoder"), (self.standard, None, "synthesis"),
                                        (self.m4, self.source, "synthesis")):
            with self.subTest(directory=directory.name, role=role):
                path = directory / "export.json"
                original = path.read_text(encoding="utf-8")
                manifest = json.loads(original)
                manifest["graphs"][role]["operators"]["CoarseWarp"] = 1
                path.write_text(json.dumps(manifest), encoding="utf-8")
                with self.assertRaises(ValueError):
                    load_graphs(directory, source)
                path.write_text(original, encoding="utf-8")

    def test_onnx_metadata_scales_must_match_profile(self):
        metadata = dict(model_id="4.25-scale8", role="synthesis", precision="coarse012",
                        checkpoint_sha256=self.source.checkpoint, geometry="fp32", scales="[8,8,4,2,1]")
        self.source.check_metadata("synthesis", metadata)
        metadata["scales"] = "[16,8,4,2,1]"
        with self.assertRaisesRegex(ValueError, "scales"):
            self.source.check_metadata("synthesis", metadata)

    def test_model_descriptor_drives_padding_and_precision(self):
        # A manifest cannot self-authorize a new model; an audited descriptor can.
        spec = replace(self.source.spec, model_id="fixture", alignment=32, precision="test")
        path = self.standard / "export.json"
        manifest = json.loads(path.read_text(encoding="utf-8"))
        manifest.update(model_id=spec.model_id, precision=spec.precision)
        manifest["profile"].update(id=spec.model_id, base_model=spec.base_model, alignment=spec.alignment)
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_graphs(self.standard)
        with (patch.dict(SUPPORTED, {(spec.model_id, spec.precision): spec}),
              patch("rife_superboost_ort._runtime.sessions._session")):
            info = open_sessions(self.standard, 129, 35, backend="cpu").info
        self.assertEqual((info.model_id, info.precision, info.padded_wh), ("fixture", "test", (160, 64)))

    def test_same_graph_two_execution_modes(self):
        stream = SimpleNamespace(cuda_stream=123)
        torch = SimpleNamespace(cuda=SimpleNamespace(Stream=lambda device: stream))
        with (patch.dict("sys.modules", torch=torch),
              patch("onnxruntime.get_available_providers", return_value=[CPU, CUDA]),
              patch("rife_superboost_ort._runtime.sessions._session") as create):
            cpu = open_sessions(self.standard, 128, 128, backend="cpu")
            cuda = open_sessions(self.standard, 128, 128, backend="cuda")
        self.assertEqual(cpu.info.graphs, cuda.info.graphs)
        self.assertEqual((cpu.info.provider, cpu.info.execution, cpu.stream), (CPU, "cpu", None))
        self.assertEqual((cuda.info.provider, cuda.info.execution, cuda.stream), (CUDA, "cuda", stream))
        self.assertFalse(cuda.async_iobinding)  # keep ORT's own synchronization on standalone CUDA
        for call in create.call_args_list[-2:]:
            (ep, config), = call.args[-1]
            self.assertEqual((ep, config["user_compute_stream"], config["use_tf32"]), (CUDA, "123", 0))

    def test_only_auto_can_fall_back(self):
        with (patch("onnxruntime.get_available_providers", return_value=[CPU]),
              patch("rife_superboost_ort._runtime.sessions._session") as create):
            for backend in ("cuda", "tensorrt", "m4"):
                with self.subTest(backend=backend), self.assertRaises(RuntimeError):
                    open_sessions(self.standard, 128, 128, backend=backend, acceleration=self.m4)
            create.assert_not_called()
            info = open_sessions(self.standard, 128, 128, acceleration=self.m4).info
            self.assertEqual((info.provider, info.graph_variant), (CPU, "standard"))
            self.assertTrue(info.fallback_reason)
            self.assertEqual([call.args[0] for call in create.call_args_list], [self.source, self.source])

    def test_corrupted_graphs(self):
        for folder, source in ((self.standard, None), (self.m4, self.source)):
            for role in ("encoder", "synthesis"):
                with self.subTest(variant=folder.name, role=role):
                    path = folder / f"{role}.onnx"
                    original = path.read_bytes()
                    path.write_bytes(b"corrupt")
                    with self.assertRaises(ValueError):
                        load_graphs(folder, source)
                    path.write_bytes(original)

    def test_variants_are_not_interchangeable(self):
        with self.assertRaises(ValueError):
            load_graphs(self.m4)
        with self.assertRaises(ValueError):
            load_graphs(self.standard, self.source)

    def test_different_encoder_even_with_matching_manifest(self):
        (self.m4 / "encoder.onnx").write_bytes(b"replacement")
        self.derived["graphs"]["encoder"]["sha256"] = hashlib.sha256(b"replacement").hexdigest()
        (self.m4 / "export.json").write_text(json.dumps(self.derived), encoding="utf-8")
        with self.assertRaises(ValueError):
            load_graphs(self.m4, self.source)

    def test_stale_plugin_rejected_before_native_loading(self):
        manifest = dict(variant="m4-full", trt_major=10, sm=89, sha256="0" * 64)
        (self.m4 / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (self.m4 / "rsb_trt_warp.dll").write_bytes(b"stale plugin")
        eps = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
        with (patch("onnxruntime.get_available_providers", return_value=eps),
              patch("onnxruntime.__version__", "1.26.0"),
              patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0"),
              patch("ctypes.CDLL") as load_dll):
            with self.assertRaisesRegex(RuntimeError, "plugin"):
                open_sessions(self.standard, 128, 128, backend="m4", acceleration=self.m4)
            load_dll.assert_not_called()

    def test_valid_legacy_dll_manifest_cannot_claim_lite(self):
        spec = SUPPORTED["4.25-lite", "coarse012"]
        folder = self.standard.parent / spec.model_id
        export(folder, spec=spec)
        bundle = folder / "trt"
        export(bundle, load_graphs(folder), spec=spec)
        data = b"scale8-only"
        manifest = dict(variant="m4-full", trt_major=10, sm=89, sha256=hashlib.sha256(data).hexdigest())
        (bundle / "plugin.json").write_text(json.dumps(manifest), encoding="utf-8")
        (bundle / "rsb_trt_warp.dll").write_bytes(data)
        with (patch("onnxruntime.get_available_providers", return_value=[TRT, CUDA]),
              patch("onnxruntime.__version__", "1.26.0"),
              patch.dict(os.environ, NVIDIA_TF32_OVERRIDE="0"), patch("ctypes.CDLL") as load_dll):
            with self.assertRaisesRegex(RuntimeError, "multi-scale"):
                open_sessions(folder, 128, 128, backend="tensorrt", acceleration=bundle)
            load_dll.assert_not_called()

    def test_unverified_trt_precision_rejected_before_sessions(self):
        eps = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
        with (patch("onnxruntime.get_available_providers", return_value=eps),
              patch("onnxruntime.__version__", "1.32.0"),
              patch("onnxruntime.InferenceSession") as create):
            with self.assertRaisesRegex(RuntimeError, "precision"):
                open_sessions(self.standard, 128, 128, backend="m4", acceleration=self.m4)
            create.assert_not_called()

    def test_reject_incompatible_derivatives(self):
        synthesis = self.derived["graphs"]["synthesis"]
        plugin = self.derived["triton"]
        for obj, key, invalid in (
            (self.derived, "checkpoint_sha256", "b" * 64),
            (self.derived, "precision", "fp16"),
            (self.derived, "scales", "[16,8,4,2,1]"),
            (self.derived["profile"], "base_model", "4.26"),
            (self.derived["profile"], "weights", "other"),
            (self.derived["profile"], "stage_scale_denominators", [16, 8, 4, 2, 1]),
            (self.derived["profile"], "padding", "reflect"),
            (synthesis, "conv_fp32", 55),
            (plugin, "source_sha256", "0" * 64),
            (plugin, "domain", "other"),
            (plugin, "packed_format", "NCHW"),
            (plugin, "planar", True),
            (plugin, "extra_plugins", ["CoarseWarp", "CoarseWarp84", "StagePack", "WarpBlend"]),
            (plugin, "scales", [2]),
            (synthesis["operators"], "FlowWarpPack", 1),
            (synthesis["operators"], "WarpBlend", 0),
        ):
            with self.subTest(field=key):
                original = obj[key]
                obj[key] = invalid
                (self.m4 / "export.json").write_text(json.dumps(self.derived), encoding="utf-8")
                obj[key] = original
                with self.assertRaises(ValueError):
                    load_graphs(self.m4, self.source)


@unittest.skipUnless((STANDARD / "export.json").is_file(), "requires the standard Scale8 export")
class SessionTests(unittest.TestCase):
    def test_standard_cpu(self):
        sessions = open_sessions(STANDARD, 129, 120, backend="standard")
        self.assertEqual(sessions.info.variant, "standard")
        self.assertEqual(sessions.info.provider, "CPUExecutionProvider")
        self.assertEqual(sessions.info.padded_wh, (256, 128))
        self.assertEqual(sessions.info.precision, "coarse012")
        self.assertIsNone(sessions.info.fallback_reason)
        for session in (sessions.encoder, sessions.synthesis):
            self.assertEqual(session.get_providers(), ["CPUExecutionProvider"])

    def test_missing_acceleration(self):
        with TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing"
            with self.assertRaises(RuntimeError):
                open_sessions(STANDARD, 128, 128, backend="m4", acceleration=missing)
            sessions = open_sessions(STANDARD, 128, 128, acceleration=missing)
            self.assertEqual(sessions.info.variant, "standard")
            self.assertTrue(sessions.info.fallback_reason)
