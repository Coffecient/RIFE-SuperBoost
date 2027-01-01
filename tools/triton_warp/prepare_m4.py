# SPDX-License-Identifier: MIT
"""Derive cumulative Triton ablations or a full runtime bundle from the portable export."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
from onnx import TensorProto, helper

if __package__:
    from .compile_aot import BUILD
    from .prepare_ort import ROOT, SOURCE, derive, retain_live_paths, save_variant
else:
    from compile_aot import BUILD
    from prepare_ort import ROOT, SOURCE, derive, retain_live_paths, save_variant
from rife_superboost_ort._runtime.models import SUPPORTED, load_graphs

DLL = "rsb_trt_warp.dll"


def replace(graph, op, name, scale, inputs, outputs, **attrs):
    plugin = helper.make_node(op, inputs, outputs, name="/triton/" + name, domain="trt.plugins",
                              plugin_namespace="rife_superboost", plugin_version="1", scale=scale, **attrs)
    # Replace the packed-input producer in place. The other output (full flow)
    # used to be produced earlier; only its live downstream uses must remain.
    nodes = []
    for node in graph.node:
        if node.output[0] == outputs[0]:
            nodes.append(plugin)
        elif node.output[0] not in outputs:
            nodes.append(node)
    retain_live_paths(graph, nodes)

    if op != "WarpBlend":  # The final RGBH shape is already declared in graph.output.
        suffix = {4: "quarter", 8: "eighth", 16: "sixteenth", 32: "thirty_second"}[scale]
        channels = 15 if op == "StagePack" else 28
        shape = [1, channels, f"height_{suffix}", f"width_{suffix}"]
        graph.value_info.append(helper.make_tensor_value_info(outputs[0], TensorProto.FLOAT, shape))
        if len(outputs) == 2:
            graph.value_info.append(helper.make_tensor_value_info(
                outputs[1], TensorProto.FLOAT, [1, 4, "height", "width"]))


def prepare(source, dest, *, full_only=False):
    model, report = derive(source, None, False, trt_plugin=True)
    spec = SUPPORTED[report["model_id"], report["precision"]]
    s0, s1, s2, s3, _ = spec.scales
    graph = model.graph
    nodes = {node.name: node for node in graph.node}

    def value(name):
        return nodes["/synthesis/" + name].output[0]

    # The first three blocks use unrounded feature cache values. Only the two
    # existing dense stages read the FP16 feature casts from the M3.3 export.
    frames = ["image0", "image1", "feature0", "feature1"]
    first_raw = value("lastconv/lastconv.1/DepthToSpace")
    second_raw = value("lastconv/lastconv.1_1/DepthToSpace")
    # The first warp does not consume an incoming flow. Alias the timestep as its
    # ignored scalar placeholder, avoiding a constant and a new graph input.
    cuts = [
        (f"w{s0}{s1}", f"warp{s0}to{s1}", s1,
         frames + ["timestep", first_raw, "timestep"], [value("Concat_13"), value("Mul")]),
        (f"w{s1}{s2}", f"warp{s1}to{s2}", s2,
         frames + [value("Mul"), second_raw, "timestep"], [value("Concat_23"), value("Add_3")]),
        ("stage", "stage", s0, frames + ["timestep"], [value("Concat_3")]),
        ("full", "blend", 1,
         ["image0", "image1", nodes[f"/triton/warp{s3}to1"].output[1], value("Cast_51")], ["output"]),
    ]
    plugins = []
    for index, (op, cut) in enumerate(zip(spec.extra_plugins, cuts, strict=True)):
        tag, name, scale, inputs, outputs = cut
        attrs = dict(prev_scale=spec.scales[index], first=int(index == 0)) if op == "CoarseWarp" else {}
        replace(graph, op, name, scale, inputs, outputs, **attrs)
        plugins.append(op)
        counts = Counter(node.op_type for node in graph.node)
        sample_count = 3 - sum(plugin != "StagePack" for plugin in plugins)
        if (counts["Conv"] != 55 or counts["FlowWarpPack"] != 2 or counts["GridSample"] != sample_count
                or any(counts[plugin] != n for plugin, n in Counter(plugins).items())):
            raise ValueError(f"Unexpected {tag} operators: {counts}")
        onnx.checker.check_model(model, full_check=True)
        report["graphs"]["synthesis"]["operators"] = dict(counts)
        report["triton"]["extra_plugins"] = plugins
        if not full_only or tag == "full":
            save_variant(source, dest if full_only else dest / tag, model, report)


def checked_plugin(path, sm, *, multiscale=False, build_root=None):
    """Check the actual AOT payload, not just the export shared with the dense-only DLL."""
    dll = path.read_bytes()
    if not dll.startswith(b"MZ") or b"rsb_register_trt_warp\0" not in dll or b"nvinfer_10.dll\0" not in dll.lower():
        raise ValueError(f"Expected a TensorRT 10 warp DLL: {path}")
    if build_root is None:
        build_root = path.parent.parent if (path.parent / "fusion_info.h").is_file() else BUILD
    kernels = ("flow8", "coarse8", "flow4", "coarse4", "stage8", "blend1")
    if multiscale and b"CoarseWarp\0" not in dll:
        raise ValueError("This model requires the multi-scale TensorRT plugin; rebuild with -Fusion")
    if b"CoarseWarp\0" in dll:
        kernels += ("stage16", "stage32", "flow16first", "flow16next", "flow32first",
                    "coarse16to8", "coarse32to16", "dense8to4", "dense4to1")
    groups = (
        (build_root, "kernel_info.h", "targetSM", ("dense1", "dense2", "planar1", "planar2")),
        (build_root / "m4", "fusion_info.h", "fusionSM", kernels),
    )
    for directory, header, symbol, names in groups:
        info = directory / header
        if not info.read_text(encoding="utf8").startswith(f"constexpr int {symbol} = {sm},"):
            raise ValueError(f"{info} does not target SM {sm}")
        for name in names:
            cubin = directory / f"{name}.cubin"
            data = cubin.read_bytes()
            # CUDA ELF64 little-endian: the low byte of e_flags holds the target SM.
            if len(data) < 64 or not data.startswith(b"\x7fELF\x02\x01") or data[48] != sm:
                raise ValueError(f"{cubin} is not an SM {sm} CUBIN")
            if data not in dll:
                raise ValueError(f"{path} does not embed {cubin}; rebuild with -Fusion")
    return dll


def prepare_runtime(source, dest, plugin, sm, *, build_root=None):
    standard = load_graphs(source)
    dll = checked_plugin(plugin, sm, multiscale="CoarseWarp" in standard.spec.fusions, build_root=build_root)
    manifest = {"sha256": hashlib.sha256(dll).hexdigest(), "sm": sm, "variant": "trt-fused", "trt_major": 10,
                "multiscale": b"CoarseWarp\0" in dll}
    prepare(source, dest, full_only=True)
    load_graphs(dest, standard)
    with TemporaryDirectory(dir=dest) as tmp:
        folder = Path(tmp)
        (folder / DLL).write_bytes(dll)
        (folder / "plugin.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")
        for name in (DLL, "plugin.json"):
            (folder / name).replace(dest / name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--output", type=Path, help="Ablation root (default: build/ort/m4/models)")
    mode.add_argument("--runtime", type=Path, help="Export only the full model plus its checked TensorRT plugin here")
    parser.add_argument("--plugin", type=Path, help=f"Runtime DLL (default: build/triton-warp/m4/{DLL})")
    parser.add_argument("--build-root", type=Path, help="AOT root used for --planar and --fusion")
    parser.add_argument("--sm", type=int, help="Runtime DLL compute capability (default: 89)")
    args = parser.parse_args()
    if args.runtime:
        prepare_runtime(args.source, args.runtime, args.plugin or (args.build_root or BUILD) / "m4" / DLL,
                        89 if args.sm is None else args.sm, build_root=args.build_root)
    elif args.plugin or args.sm is not None or args.build_root:
        parser.error("--plugin, --build-root and --sm require --runtime")
    else:
        prepare(args.source, args.output or ROOT / "build/ort/m4/models")
