# SPDX-License-Identifier: MIT
"""Export and check standard RIFE coarse012 ONNX graphs with RGBH frame IO."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools/export"), str(ROOT / "packages/ort/src")]
from assets import MODELS, build_reference, read_prepared_models, sha256, write_json
from network import Optimized
from rife_superboost_ort._runtime.models import ModelSpec, SCALE8, SUPPORTED

MODEL = SCALE8.model_id
FP32, FP16 = TensorProto.FLOAT, TensorProto.FLOAT16


class Encoder(nn.Module):
    """Convert RGBH storage once, keeping the encoder and feature cache in FP32."""

    def __init__(self, model: Optimized) -> None:
        super().__init__()
        self.encode = model.encode

    def forward(self, image):
        return self.encode(image.float())


class Synthesis(nn.Module):
    """Reuse the portable coarse012 arithmetic, rounding only the final RGB storage."""

    def __init__(self, model: Optimized) -> None:
        super().__init__()
        self.synthesis = model.synthesis

    def forward(self, image0, image1, feature0, feature1, timestep):
        return self.synthesis(image0.float(), image1.float(), feature0, feature1, timestep).half()


def audit(graph: onnx.ModelProto, role: str, spec: ModelSpec = SCALE8) -> dict:
    """Check graph types, not just the initializer types or the metadata label."""
    onnx.checker.check_model(graph, full_check=True)
    if [(op.domain, op.version) for op in graph.opset_import] != [("", 16)]:
        raise ValueError("Only standard ONNX opset 16 is expected")
    net = onnx.shape_inference.infer_shapes(graph, strict_mode=True).graph
    types = {v.name: v.type.tensor_type.elem_type for v in (*net.input, *net.output, *net.value_info)}
    types.update({v.name: v.data_type for v in net.initializer})
    for value in (*net.input, *net.output):
        time = value.name == "timestep"
        feature = value.name.startswith("feature")
        shape = [d.dim_param or d.dim_value for d in value.type.tensor_type.shape.dim]
        expected = [1, 1, 1, 1] if time else [1, 4 if feature else 3, "height", "width"]
        if shape != expected or types[value.name] != (FP32 if time or feature else FP16):
            raise ValueError(f"Unexpected {role} IO: {value}")

    conv = []
    half_residuals = Counter()
    counts = Counter(n.op_type for n in net.node)
    for node in net.node:
        if node.domain or node.op_type in ("Clip", "ConvTranspose"):
            raise ValueError(f"Unexpected operator: {node.name}")
        if node.op_type == "Conv":
            dtype = types[node.output[0]]
            if any(types[name] != dtype for name in node.input if name):
                raise ValueError(f"Unexpected convolution cast: {node.name}")
            conv.append(dtype)
        if node.op_type in ("Mul", "Add") and types[node.output[0]] == FP16:
            half_residuals[node.op_type] += 1
        if node.op_type in ("GridSample", "Resize", "Sigmoid"):
            if types[node.input[0]] != FP32 or types[node.output[0]] != FP32:
                raise ValueError(f"Lost FP32 geometry or blend: {node.name}")
            if node.op_type == "GridSample" and types[node.input[1]] != FP32:
                raise ValueError(f"Lost FP32 sampling coordinates: {node.name}")
            attrs = {attr.name: onnx.helper.get_attribute_value(attr) for attr in node.attribute}
            if node.op_type == "GridSample" and attrs != {
                "align_corners": 1, "mode": b"bilinear", "padding_mode": b"border"
            }:
                raise ValueError(f"Changed warp sampling convention: {node.name}")
            if node.op_type == "Resize" and (attrs.get("mode") != b"linear" or
                                             attrs.get("coordinate_transformation_mode") != b"half_pixel"):
                raise ValueError(f"Changed resize convention: {node.name}")
    encoder = role == "encoder"
    fp32, fp16 = spec.convolutions(role)
    if conv != [FP32] * fp32 + [FP16] * fp16:
        raise ValueError(f"Unexpected {role} convolution precision sequence: {conv}")
    if counts["GridSample"] != (0 if encoder else len(spec.scales)):
        raise ValueError(f"Unexpected {role} sampling count")
    if not encoder and half_residuals != {"Mul": 16, "Add": 16}:
        raise ValueError(f"Expected 8 half residuals in each refinement block, got {half_residuals}")
    return {"conv_fp32": conv.count(FP32), "conv_fp16": conv.count(FP16),
            "half_residual_ops": dict(half_residuals), "operators": dict(counts)}


def check_cpu(folder: Path, model: Optimized) -> list[dict]:
    """Compare both exported stages to eager inference on two moving, smooth RGB pairs."""
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    encoder, synthesis = (ort.InferenceSession(str(folder / f"{role}.onnx"), options,
                                              providers=["CPUExecutionProvider"])
                          for role in ("encoder", "synthesis"))
    results = []
    for h, w in ((128, 256), (256, 128)):
        y, x = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        a = torch.stack((torch.sin(x / 11), torch.cos(y / 9), torch.sin((x + y) / 15)))
        a = (a * .4 + .5).unsqueeze(0).half()
        b = torch.roll(a, (2, 5), (2, 3))
        feeds = {"image0": a.numpy(), "image1": b.numpy()}
        for index, image in enumerate((a, b)):
            feature, = encoder.run(["feature"], {"image": image.numpy()})
            expected = model.encode(image.float()).numpy()
            np.testing.assert_allclose(feature, expected, atol=1e-4, rtol=1e-4, equal_nan=False)
            feeds[f"feature{index}"] = feature
        for phase in (.25, .5, .75):
            t = torch.full((1, 1, 1, 1), phase)
            actual, = synthesis.run(["output"], {**feeds, "timestep": t.numpy()})
            expected = model(a.float(), b.float(), t).half().numpy()
            if actual.shape != expected.shape or actual.dtype != np.float16:
                raise ValueError(f"Unexpected synthesis output: {actual.shape}, {actual.dtype}")
            delta = actual.astype(np.float32) - expected.astype(np.float32)
            mae, rmse = float(np.abs(delta).mean()), float(np.sqrt(np.mean(delta ** 2)))
            # CPU EP may emulate half in float. These regression limits apply
            # to the smooth fixture only, not to arbitrary video content.
            if not (mae <= .0001 and rmse <= .0005):
                raise ValueError(f"{w}x{h} t={phase}: MAE={mae}, RMSE={rmse}")
            results.append({"height": h, "width": w, "t": phase, "mae": mae, "rmse": rmse,
                            "max_abs": float(np.abs(delta).max())})
    return results


def resolve_model(model_id: str) -> tuple[ModelSpec, dict, dict]:
    """Match the runtime contract to pinned assets before reading any weights."""
    spec = SUPPORTED.get((model_id, "coarse012"))
    if spec is None:
        raise ValueError(f"Unsupported coarse012 model: {model_id}")
    asset = read_prepared_models()[model_id]
    profile = asset.get("inference_profile")
    if profile is None:
        # Native scales live in the official reference, not in the tuned profiles.
        reference = asset["reference_profile"]
        padding = reference["padding"]
        if padding["mode"] != "constant" or padding["value"] != 0 or padding["sides"] != ["right", "bottom"]:
            raise ValueError(f"Unsupported padding for {model_id}")
        profile = {"id": model_id, "base_model": model_id,
                   "stage_scale_denominators": reference["stage_scale_denominators"],
                   "alignment": padding["default_alignment"], "padding": "right-bottom-zero",
                   "geometry": "fp32", "weights": "unchanged"}
    spec.check_profile(profile)
    return spec, asset, profile


@torch.inference_mode()
def export(folder: Path, models_dir: Path, model_id: str = MODEL) -> None:
    """Derive both stages from the same verified checkpoint, without a TRT installation."""
    spec, asset, profile = resolve_model(model_id)
    reference, parameters = build_reference(asset, models_dir=models_dir)
    model = Optimized(reference).eval().requires_grad_(False)
    model.synthesis.use_coarse012()
    metadata = {"project": "RIFE-SuperBoost", "model_id": spec.model_id, "precision": spec.precision,
                "geometry": spec.geometry, "scales": json.dumps(reference.scales),
                "checkpoint_sha256": parameters["checkpoint_sha256"], "license": "MIT; Copyright (c) 2021 hzwer"}
    a, b = torch.zeros(1, 3, 128, 256, dtype=torch.float16), torch.ones(1, 3, 128, 256, dtype=torch.float16)
    t = torch.full((1, 1, 1, 1), .5)
    fa, fb = model.encode(a.float()), model.encode(b.float())
    graphs = {}
    for role, module, inputs, names, result in (
        ("encoder", Encoder(model), (a,), ["image"], "feature"),
        ("synthesis", Synthesis(model), (a, b, fa, fb, t),
         ["image0", "image1", "feature0", "feature1", "timestep"], "output"),
    ):
        path = folder / f"{role}.onnx"
        axes = {n: {2: "height", 3: "width"} for n in [*names, result] if n != "timestep"}
        torch.onnx.export(module.eval(), inputs, str(path), input_names=names, output_names=[result],
                          dynamic_axes=axes, opset_version=16, dynamo=False, external_data=False)
        graph = onnx.load(path)
        onnx.helper.set_model_props(graph, {**metadata, "role": role})
        checks = audit(graph, role, spec)
        onnx.save(graph, path)
        graphs[role] = {"file": path.name, "sha256": sha256(path), **checks}
    report = {**metadata, "profile": profile, "graphs": graphs,
              "versions": {"torch": torch.__version__, "onnx": onnx.__version__, "onnxruntime": ort.__version__},
              "ort_cpu_vs_eager": check_cpu(folder, model)}
    shutil.copyfile(MODELS / "licenses/practical-rife/LICENSE", folder / "LICENSE.Practical-RIFE")
    write_json(folder / "export.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=sorted(name for name, precision in SUPPORTED if precision == "coarse012"),
                        default=MODEL, help="Model and scale profile (default: %(default)s).")
    parser.add_argument("--models-dir", type=Path, default=MODELS, help="Read-only root of the pinned model assets.")
    parser.add_argument("--output", type=Path, default=ROOT / "build/ort", help="Output root; model ID is appended.")
    args = parser.parse_args()
    destination = (args.output / args.model).resolve()
    if not destination.is_relative_to(ROOT):
        parser.error("Output must stay inside the project")
    torch.set_num_threads(4)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination) as temp:
        export(Path(temp), args.models_dir, args.model)
        for name in ("encoder.onnx", "synthesis.onnx", "LICENSE.Practical-RIFE", "export.json"):
            (Path(temp) / name).replace(destination / name)
    print(f"Verified portable coarse012 graphs: {destination}")


if __name__ == "__main__":
    main()
