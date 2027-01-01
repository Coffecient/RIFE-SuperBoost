# SPDX-License-Identifier: MIT
"""Inspect CPU optimized Conv I/O or validate a TensorRT synthesis cold-build layer log."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "packages/ort/src"))
from rife_superboost_ort._runtime.models import load_graphs
from rife_superboost_ort._runtime.sessions import open_sessions


def check_cpu(model_dir):
    """Dump the actual CPU session optimization, never the original weight labels."""
    import onnx  # optional diagnostic dependency, not needed by the runtime

    constructor = ort.InferenceSession
    counts = {}
    with TemporaryDirectory() as tmp:
        def dump(model, options, **kwargs):
            options.optimized_model_filepath = str(Path(tmp) / Path(model).name)
            return constructor(model, options, **kwargs)

        # The CPU sessions use dynamic H/W; no image allocation or inference here.
        with patch.object(ort, "InferenceSession", dump):
            sessions = open_sessions(model_dir, 1, 1, backend="cpu")
        for role in ("encoder", "synthesis"):
            graph = onnx.shape_inference.infer_shapes(onnx.load(Path(tmp) / f"{role}.onnx"), strict_mode=True).graph
            types = {v.name: v.type.tensor_type.elem_type for v in (*graph.input, *graph.value_info, *graph.output)}
            conv = [(types[n.input[0]], types[n.output[0]]) for n in graph.node if n.op_type == "Conv"]
            expected = sum(sessions.info.graphs.spec.convolutions(role))
            if conv != [(onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT)] * expected:
                raise ValueError(f"Expected CPU FP32 promotion for {role}; got {Counter(conv)}")
            counts[f"{role}_fp32"] = len(conv)
    return {**counts, "synthesis_fp16": 0}


def check_trt(model_dir, log):
    """Accept a single verbose cold-build log or its extracted Layer(...) lines."""
    spec = load_graphs(model_dir).spec
    # Windows native logs can mix UTF-16LE and UTF-8.
    text = log.read_bytes().replace(b"\0", b"").decode(errors="replace")
    conv = []
    for line in text.splitlines():
        if not all(token in line for token in ("Layer(", "Convolution)", "/synthesis/", "Tactic:")):
            continue
        sides = [re.search(r"\((\w+)\[", part) for part in line.split(" -> ")]
        if len(sides) != 2 or not all(sides):
            raise ValueError(f"Unrecognized TensorRT layer: {line}")
        conv.append(tuple(m[1] for m in sides))
    fp32, fp16 = spec.synthesis_conv
    if conv != [("Float", "Float")] * fp32 + [("Half", "Half")] * fp16:
        raise ValueError(f"Expected {fp32} FP32 then {fp16} FP16 synthesis layers; got {Counter(conv)}")
    return dict(synthesis_fp32=fp32, synthesis_fp16=fp16)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path, help="Portable model export")
    parser.add_argument("--trt-log", type=Path, help="Inspect this TRT log instead of CPU optimization")
    args = parser.parse_args()
    result = check_trt(args.model_dir, args.trt_log) if args.trt_log else check_cpu(args.model_dir)
    print(json.dumps(result))
