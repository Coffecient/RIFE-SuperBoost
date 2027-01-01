# SPDX-License-Identifier: MIT
"""Derive CUDA-op or TRT-plugin variants from audited portable coarse012 exports."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "packages/ort/src"))
from rife_superboost_ort._runtime.models import load_graphs

SOURCE = ROOT / "build/ort/4.25-scale8"
DEST = ROOT / "build/ort/m3/models"
# Only these exact synthesis graphs have been audited for the named cuts.
# A new export must be checked before using any of the native kernels.
SYNTHESIS_SHA256 = {
    "4.25-scale8": "700a95d0941af4e6f41c73eec9a6ffee6fbeacc3b1944d4a6e238b3641c020c9",
    "4.26-scale8": "d89d7991c5ef5f7e6e544b93668c1c03f2dd013bf93577df8c2793c33f554d4b",
    "4.25": "d6ae37704ee12f35432d40bd9b60f574630ebe14d4129073d5d3c5369b1a0fda",
    "4.26": "e3b5e2fb1aaec63c8f98a5e8b7f02059fd37a0e99718bc7aab7b3ad6299d239b",
    "4.25-lite": "80c9a61ace09cb3f58754743d457f4ab963849cb517c2991d97b28a79d7d9e13",
}
# Indexed by block, not scale: Lite's two FP16 inputs are at 1/4 and 1.
CUTS = {
    3: ("Add_3", "lastconv/lastconv.1_2/DepthToSpace", "Add_7", "Cast_40"),
    4: ("Add_7", "Cast_41", "Add_11", "Cast_50"),
}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def retain_live_paths(graph, nodes):
    """Keep shared coordinates, casts and blend paths while any stage consumes them."""
    live = {value.name for value in graph.output}
    keep = []
    for node in reversed(nodes):
        if live.intersection(node.output):
            keep.append(node)
            live.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(keep))
    if any(weight.name not in live for weight in graph.initializer):
        raise ValueError("Unexpected dead weights")


def rewrite(model, scales, planar, *, trt_plugin=False, tail=(4, 2, 1)):
    if tail != (4, 2, 1) and (tail != (8, 4, 1) or not trt_plugin or planar):
        raise ValueError(f"Unsupported refinement/layout: {tail}; Lite requires the full HWC8 TRT build")
    if not scales or len(set(scales)) != len(scales) or not set(scales) <= set(tail[1:]):
        raise ValueError(f"Invalid refinement scales {scales} for {tail}")
    graph = model.graph
    weights = {w.name: w for w in graph.initializer}
    nodes = {n.name: n for n in graph.node}
    # Only a CUDA custom op needs a different ONNX shape for 32 physical lanes.
    # TensorRT's HWC8 is a storage format of the original 28-channel tensor.
    explicit_nhwc = not planar and not trt_plugin
    domain = "trt.plugins" if trt_plugin else "rsb.triton"
    plugin_attrs = dict(plugin_namespace="rife_superboost", plugin_version="1") if trt_plugin else {}
    model.opset_import.append(helper.make_opsetid(domain, 1))

    def output(name):
        return nodes["/synthesis/" + name].output[0]

    replacements = {}
    removed = set()
    for scale in scales:
        block = 4 if scale == 1 else 3
        prev_scale = tail[block - 3]
        previous, raw, updated, cast = CUTS[block]
        removed.add("/synthesis/" + updated)
        name = f"/triton/warp{prev_scale}to{scale}"
        packed = name + "/nhwc" if explicit_nhwc else output(cast)
        # Preserve the legacy ABI and graph bytes for 4->2 and 2->1.
        attrs = dict(plugin_attrs)
        if tail != (4, 2, 1):
            attrs["prev_scale"] = prev_scale
        warp = helper.make_node(
            "FlowWarpPack", ["image0", "image1", output("Cast_24"), output("Cast_26"),
                             output(previous), output(raw), "timestep"],
            [packed, output(updated)], name=name, domain=domain, scale=scale, planar=int(planar), **attrs)
        replacement = [warp]
        if explicit_nhwc:
            # Expose all 32 lanes to ONNX. Zero-weight the padding instead of
            # adding a Slice that would force a 28-channel materialization.
            replacement.append(helper.make_node("Transpose", [packed], [output(cast)],
                                                name=name + "/to_nchw", perm=[0, 3, 1, 2]))
            weight = weights[f"synthesis.blocks.{block}.conv0.0.0.weight"]
            coeffs = numpy_helper.to_array(weight)
            if coeffs.dtype != np.float16 or coeffs.shape[1:] != (28, 3, 3):
                raise ValueError(f"Unexpected convolution shape for {name}")
            padded = np.pad(coeffs, ((0, 0), (0, 4), (0, 0), (0, 0)))
            weight.CopyFrom(numpy_helper.from_array(padded, weight.name))
        replacements["/synthesis/" + cast] = replacement

        suffix = {1: "", 2: "_half", 4: "_quarter"}[scale]
        h, w = "height" + suffix, "width" + suffix
        shape = [1, h, w, 32] if explicit_nhwc else [1, 28, h, w]
        graph.value_info.extend([
            helper.make_tensor_value_info(packed, TensorProto.FLOAT16, shape),
            helper.make_tensor_value_info(output(updated), TensorProto.FLOAT, [1, 4, "height", "width"]),
        ])

    expanded = [node for old in graph.node if old.name not in removed
                for node in replacements.get(old.name, [old])]
    retain_live_paths(graph, expanded)
    counts = Counter(n.op_type for n in graph.node)
    if (counts["Conv"], counts["GridSample"], counts["FlowWarpPack"]) != (55, 5 - len(scales), len(scales)):
        raise ValueError(f"Unexpected graph after rewrite: {counts}")
    onnx.checker.check_model(model, full_check=True)
    return dict(counts)


def derive(source, scales, planar, *, trt_plugin=False):
    standard = load_graphs(source)
    spec = standard.spec
    if standard.synthesis_sha256 != SYNTHESIS_SHA256.get(spec.model_id):
        raise ValueError(f"Unaudited {spec.model_id} synthesis graph; recheck cut points")
    report = json.loads((source / "export.json").read_text(encoding="utf8"))
    if scales is None:
        scales = list(spec.scales[-2:])
    model = onnx.load(source / "synthesis.onnx")
    for role, graph in (("encoder", onnx.load(source / "encoder.onnx")), ("synthesis", model)):
        standard.check_metadata(role, {item.key: item.value for item in graph.metadata_props})
    report["graphs"]["synthesis"]["operators"] = rewrite(
        model, scales, planar, trt_plugin=trt_plugin, tail=spec.scales[-3:])
    report["triton"] = dict(source_sha256=standard.synthesis_sha256, scales=scales, planar=planar)
    if trt_plugin:
        report["triton"]["domain"] = "trt.plugins"
        if not planar:
            report["triton"]["packed_format"] = "HWC8"
    return model, report


def save_variant(source, dest, model, report):
    if dest.resolve() == source.resolve():
        raise ValueError("Do not overwrite the portable model")
    dest.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        for name in ("encoder.onnx", "LICENSE.Practical-RIFE"):
            shutil.copyfile(source / name, folder / name)
        onnx.save(model, folder / "synthesis.onnx")
        report["graphs"]["synthesis"]["sha256"] = digest(folder / "synthesis.onnx")
        # The portable CPU checks did not exercise these custom nodes.
        report.pop("ort_cpu_vs_eager", None)
        (folder / "export.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
        for name in ("encoder.onnx", "synthesis.onnx", "LICENSE.Practical-RIFE", "export.json"):
            (folder / name).replace(dest / name)
    print(dest, report["graphs"]["synthesis"]["sha256"])


def prepare(source, dest, scales, planar, *, trt_plugin=False):
    model, report = derive(source, scales, planar, trt_plugin=trt_plugin)
    save_variant(source, dest, model, report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, help="Output root; defaults to m3/models, m32/model or m33/model")
    parser.add_argument("--trt-plugin", action="store_true",
                        help="Emit only the two-stage trt.plugins model instead of the CUDA-op variants")
    parser.add_argument("--hwc8", action="store_true",
                        help="Use physical HWC8 output for both TRT plugin stages, keeping logical NCHW")
    args = parser.parse_args()
    if args.hwc8 and not args.trt_plugin:
        parser.error("--hwc8 requires --trt-plugin")
    if args.trt_plugin:
        folder = "m33" if args.hwc8 else "m32"
        prepare(args.source, args.output or ROOT / "build/ort" / folder / "model",
                None, not args.hwc8, trt_plugin=True)
    else:
        for tag, scales, planar in (("last", [1], True), ("both", [2, 1], True), ("nhwc", [2, 1], False)):
            prepare(args.source, (args.output or DEST) / tag, scales, planar)
