# SPDX-License-Identifier: MIT
"""Check ORT profile selection and, when RSB_MODELS_DIR is set, the real CPU exports."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import onnx
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/optimize"))
import export_ort
from rife_superboost_ort._runtime.models import load_graphs
from tools.triton_warp import prepare_m4, prepare_ort


CASES = {
    "4.25-scale8": ("4.25", [8, 8, 4, 2, 1]),
    "4.26-scale8": ("4.26", [8, 8, 4, 2, 1]),
    "4.25": ("4.25", [16, 8, 4, 2, 1]),
    "4.26": ("4.26", [16, 8, 4, 2, 1]),
    "4.25-lite": ("4.25-lite", [32, 16, 8, 4, 1]),
}


class ExportTests(unittest.TestCase):
    def test_profiles_match_their_pinned_checkpoints(self):
        assets = export_ort.read_prepared_models()
        for name, (base, scales) in CASES.items():
            with self.subTest(name=name):
                spec, asset, profile = export_ort.resolve_model(name)
                self.assertEqual(spec.model_id, name)
                self.assertEqual(asset["checkpoint"], assets[base]["checkpoint"])
                self.assertEqual(asset["reference_profile"]["stage_scale_denominators"], scales)
                self.assertEqual(profile, dict(id=name, base_model=base, stage_scale_denominators=scales,
                                               alignment=128, padding="right-bottom-zero",
                                               geometry="fp32", weights="unchanged"))

    def test_unregistered_asset_is_not_an_export_target(self):
        with self.assertRaises(ValueError):
            export_ort.resolve_model("4.26-large")

    def test_lite_rejects_legacy_layout_or_wrong_scales(self):
        for scales, planar, trt in (([4, 1], True, True), ([4, 1], False, False), ([2, 1], False, True)):
            with self.subTest(scales=scales, planar=planar, trt=trt), self.assertRaises(ValueError):
                prepare_ort.rewrite(onnx.ModelProto(), scales, planar, trt_plugin=trt, tail=(8, 4, 1))

    def test_old_plugin_rejected_before_packaging_new_scales(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / prepare_m4.DLL
            path.write_bytes(b"MZrsb_register_trt_warp\0nvinfer_10.dll\0CoarseWarp88\0CoarseWarp84\0")
            with self.assertRaisesRegex(ValueError, "multi-scale"):
                prepare_m4.checked_plugin(path, 89, multiscale=True)

    def test_native_profile_drift_fails_before_loading_weights(self):
        for field, invalid in (("stage_scale_denominators", [8, 8, 4, 2, 1]),
                               ("padding", {"mode": "reflect"})):
            assets = export_ort.read_prepared_models()
            assets["4.25-lite"]["reference_profile"][field] = invalid
            with (self.subTest(field=field), patch.object(export_ort, "read_prepared_models", return_value=assets),
                  self.assertRaises(ValueError)):
                export_ort.resolve_model("4.25-lite")

    @unittest.skipUnless(os.environ.get("RSB_MODELS_DIR"), "set RSB_MODELS_DIR to the pinned model root")
    def test_export_and_load_all_profiles(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory(dir=ROOT) as output:
            for name, (_, scales) in CASES.items():
                argv = ["export_ort.py", "--models-dir", os.environ["RSB_MODELS_DIR"], "--output", output]
                if name != "4.25-scale8":  # also exercise the unchanged CLI default
                    argv.extend(("--model", name))
                with self.subTest(name=name), patch.object(sys, "argv", argv):
                    export_ort.main()
                    folder = Path(output) / name
                    graphs = load_graphs(folder)
                    self.assertEqual(graphs.spec.model_id, name)
                    report = json.loads((folder / "export.json").read_text(encoding="utf-8"))
                    self.assertEqual(json.loads(report["scales"]), scales)
                    self.assertEqual(len(report["ort_cpu_vs_eager"]), 6)
                    for role in ("encoder", "synthesis"):
                        model = onnx.load(folder / f"{role}.onnx")
                        graphs.check_metadata(role, {p.key: p.value for p in model.metadata_props})
                    self.check_fusion(folder, scales)

    def check_fusion(self, folder, scales):
        # No TensorRT installation or GPU needed to inspect all six ABI boundaries.
        derived = folder / "fused"
        prepare_m4.prepare(folder, derived, full_only=True)
        fused = load_graphs(derived, load_graphs(folder))
        graph = onnx.load(derived / "synthesis.onnx").graph
        nodes = [n for n in graph.node if n.domain]
        self.assertEqual([n.op_type for n in nodes], [
            "StagePack", *fused.spec.extra_plugins[:2], "FlowWarpPack", "FlowWarpPack", "WarpBlend"])
        self.assertFalse(any(n.op_type == "GridSample" for n in graph.node))
        attrs = [{a.name: onnx.helper.get_attribute_value(a) for a in n.attribute} for n in nodes]
        self.assertEqual([a["scale"] for a in attrs], [*scales, 1])
        for index in range(1, 5):
            node = nodes[index]
            self.assertEqual(node.domain, "trt.plugins")
            self.assertEqual(node.input[4], "timestep" if index == 1 else nodes[index - 1].output[1])
            if node.op_type == "CoarseWarp":
                self.assertEqual(attrs[index]["first"], int(index == 1))
                self.assertEqual(attrs[index]["prev_scale"], scales[index - 1])
            if node.op_type == "FlowWarpPack":
                self.assertEqual(attrs[index]["planar"], 0)
                if scales[0] == 32:
                    self.assertEqual(attrs[index]["prev_scale"], scales[index - 1])
                else:
                    self.assertNotIn("prev_scale", attrs[index])
        self.assertEqual(nodes[-1].input[2], nodes[-2].output[1])
