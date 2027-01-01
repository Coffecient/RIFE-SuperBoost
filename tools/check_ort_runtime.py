# SPDX-License-Identifier: MIT
"""Check the NumPy example against uncached ORT and optionally time Host delivery."""

import argparse
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "packages/ort/src"), str(ROOT / "examples")]
from ort_numpy import three_frames
from rife_superboost_ort import Frame, Interpolator
from rife_superboost_ort._runtime.sessions import open_sessions


TARGETS = {
    "cpu": ("standard", "cpu", "CPUExecutionProvider"),
    "cuda": ("standard", "cuda", "CUDAExecutionProvider"),
    "tensorrt": ("trt-fused", "cuda", "TensorrtExecutionProvider"),
    "migraphx": ("standard", "migraphx",
                 "AMDGPUExecutionProvider" if sys.platform == "win32" else "MIGraphXExecutionProvider"),
}


def compiled_programs(session, provider):
    """Report cache evidence, not the Windows package or ORT plugin ABI version."""
    cache = session.get_provider_options()[provider].get("cache_dir")
    programs = []
    if cache:
        for path in sorted(Path(cache).glob("*.mxr")):
            with path.open("rb") as stream:
                header = stream.read(256)
            # MIGraphX 2.x MessagePack header (fixstr); unknown formats stay unknown.
            match = re.search(rb"migraphx_version[\xa0-\xbf](\d+\.\d+\.\d+)", header)
            programs.append(dict(path=str(path), bytes=path.stat().st_size,
                                 migraphx_version=match[1].decode() if match else None))
    return programs


def frames(path):
    if path:
        images = np.load(path, allow_pickle=False, mmap_mode="r")
        if (not isinstance(images, np.ndarray) or images.ndim != 4 or images.shape[1] != 3
                or len(images) < 3 or images.dtype != np.float16):
            raise ValueError("Expected a float16 [N,3,H,W] .npy with at least three frames")
        return images
    y, x = np.mgrid[:99, :201]
    rgb = np.stack((np.sin(x / 11), np.cos(y / 9), np.sin((x + y) / 15)))
    base = (rgb * .4 + .5).astype(np.float16)
    return np.stack([np.roll(base, i * 5, axis=2) for i in range(4)])


def check_target(info, backend):
    if info.fallback_reason or (info.graph_variant, info.execution, info.provider) != TARGETS[backend]:
        raise RuntimeError(f"Unexpected execution path: {info}")


def reference(images, options):
    """Independent Host feed/fetch. Drop both sessions before allocating the runtime."""
    sessions = open_sessions(**options)
    info = sessions.info
    check_target(info, options["backend"])
    pw, ph = info.padded_wh
    _, _, h, w = images.shape
    expected = []
    for left, right, t in ((0, 1, .25), (0, 1, .75), (1, 2, .5)):
        feeds = {"timestep": np.full((1, 1, 1, 1), t, np.float32)}
        for side, i in enumerate((left, right)):
            rgb = np.zeros((1, 3, ph, pw), np.float16)
            rgb[0, :, :h, :w] = images[i]
            feeds[f"image{side}"] = rgb
            feeds[f"feature{side}"], = sessions.encoder.run(["feature"], {"image": rgb})
        output, = sessions.synthesis.run(["output"], feeds)
        expected.append(output[0, :, :h, :w].copy())
    return info, expected


def compare_pixels(results, expected, labels, reference):
    """Loose RGBH smoke checks, not a quality guarantee."""
    metrics = {}
    for name, pixels, target in zip(labels, results, expected, strict=True):
        if pixels.shape != target.shape or not np.isfinite(target).all():
            raise ValueError(f"{name}: incompatible or non-finite {reference} reference")
        delta = np.abs(np.subtract(pixels, target, dtype=np.float32))
        metrics[name] = dict(mae=float(delta.mean()), p99=float(np.percentile(delta, 99)),
                             max_abs=float(delta.max()))
        if not (metrics[name]["mae"] <= .001 and metrics[name]["p99"] <= .01 and metrics[name]["max_abs"] <= .25):
            raise ValueError(f"{name}: excessive difference from {reference}: {metrics[name]}")
    return metrics


def verify(rsb, images, expected):
    calls = Counter()
    partitions = {}
    amd_sessions = {}
    method = "run" if rsb.info.execution == "cpu" else "run_with_iobinding"
    run = getattr(ort.InferenceSession, method)

    def observed(session, *args, **kwargs):
        role = session.get_modelmeta().custom_metadata_map["role"]
        if not calls[role] and rsb.info.execution == "migraphx":
            amd_sessions[role] = session
            partitions[role] = Counter(node.op_type for part in session.get_provider_graph_assignment_info()
                                       for node in part.get_nodes())
        calls[role] += 1
        return run(session, *args, **kwargs)

    with patch.object(ort.InferenceSession, method, observed):
        results = three_frames(rsb, images[:3], source="check")
    stats = rsb.stats
    if calls != {"encoder": 3, "synthesis": 3} or (stats.encodes, stats.syntheses, stats.hits) != (3, 3, 3):
        raise RuntimeError(f"Unexpected work: {calls}, {stats}")

    a, b = (Frame(("check", i), images[i]) for i in (0, 1))
    early, late = rsb.submit(a, b, .25), rsb.submit(a, b, .75)
    # Check delivery against these exact requests, not a second GPU execution:
    # some MIGraphX tactics vary in their last FP16 bit even on serial repeats.
    if rsb.info.execution == "migraphx":
        h, w = images.shape[-2:]
        delivered = [rsb._backend._worker.result(req._slot)[0, :, :h, :w].copy() for req in (late, early)]
    else:
        delivered = [results[1], results[0]]
    reverse = late.result(), early.result()
    if rsb.stats.encodes != 3 or rsb.stats.syntheses != 5:
        raise RuntimeError(f"Unexpected work on repeated endpoints: {rsb.stats}")
    for i, pixels in enumerate((*results, *reverse)):
        if pixels.shape != images.shape[1:] or pixels.dtype != np.float16 or not np.isfinite(pixels).all():
            raise ValueError(f"Invalid RGBH result at index {i}")
    for pixels, original in zip(reverse, delivered, strict=True):
        np.testing.assert_array_equal(pixels.view(np.uint16), original.view(np.uint16))
    report = dict(calls=calls, stats=asdict(stats), reverse_bitwise=True,
                  sha256=[hashlib.sha256(x).hexdigest() for x in results])
    if rsb.info.execution == "migraphx":
        report["amd_ep_library"] = rsb.info.amd_ep_library
        report["amd_nodes"] = partitions
        labels = ("AB@0.25", "AB@0.75", "BC@0.5")
        report["vs_cpu"] = compare_pixels(results, expected, labels, "CPU")
        report["repeat_vs_first"] = compare_pixels(reverse[::-1], results[:2], labels[:2], "first run")
        report["repeat_bitwise"] = all(np.array_equal(a.view(np.uint16), b.view(np.uint16))
                                       for a, b in zip(reverse[::-1], results[:2], strict=True))
        report["amd_programs"] = {
            role: compiled_programs(session, rsb.info.provider)
            for role, session in amd_sessions.items()
        }
    else:
        for pixels, target in zip(results, expected, strict=True):
            np.testing.assert_array_equal(pixels.view(np.uint16), target.view(np.uint16))
    return report


def measure(rsb, images, runs, depth):
    """Unique timeline keys even on short clips: one new right endpoint per timed pair."""
    warmup = min(runs, 16)
    sequence = [Frame((depth, i), images[i % len(images)]) for i in range(-warmup, runs + 1)]
    out = np.empty(images.shape[1:], np.float16)

    def loop(start, stop):
        pending = deque()
        latency, deliveries = [], []
        begin = perf_counter()
        for i in range(start, stop + depth):
            if pending and (len(pending) == depth or i >= stop):
                submitted, request = pending.popleft()
                request.result(out)
                now = perf_counter()
                latency.append((now - submitted) * 1000)
                deliveries.append((now - begin) * 1000)
            if i < stop:
                pending.append((perf_counter(), rsb.submit(sequence[i], sequence[i + 1], .5)))
        return latency, deliveries

    loop(0, warmup)
    before = rsb.stats
    latency, deliveries = loop(warmup, warmup + runs)
    if rsb.stats.encodes - before.encodes != runs or rsb.stats.syntheses - before.syntheses != runs:
        raise RuntimeError("Expected one new encoding and one synthesis per midpoint")
    return dict(depth=depth, runs=runs, warmup=warmup, ms_per_frame=deliveries[-1] / runs,
                fps=1000 * runs / deliveries[-1], latency_p50_ms=float(np.median(latency)),
                interval_p99_ms=float(np.percentile(np.diff(deliveries), 99)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--backend", choices=TARGETS, default="cpu")
    parser.add_argument("--acceleration", type=Path, help="Override the installed TensorRT backend with a trusted local bundle")
    parser.add_argument("--amd-ep-library", type=Path, help="Register a trusted AMD plugin instead of auto-discovery")
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--amd-device-id", type=lambda value: int(value, 0))
    selector.add_argument("--amd-device-index", type=int)
    parser.add_argument("--cache-dir", type=Path, help="MIGraphX or TensorRT cache (temporary by default for TRT)")
    parser.add_argument("--frames", type=Path, help="RGBH [N,3,H,W] .npy; default: moving synthetic pattern")
    parser.add_argument("--runs", type=int, default=0, help="Timed pairs at each depth (0 disables timing)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.backend != "migraphx" and any(v is not None for v in
                                           (args.amd_ep_library, args.amd_device_id, args.amd_device_index)):
        parser.error("AMD options require --backend migraphx")
    if args.backend != "tensorrt" and args.acceleration is not None:
        parser.error("--acceleration requires --backend tensorrt")
    if args.runs < 0 or args.runs == 1:
        parser.error("--runs must be 0 or at least 2")
    images = frames(args.frames)
    _, _, h, w = images.shape
    # Rebuilding TRT plans independently can change tactics and hence exact pixels.
    with ExitStack() as stack:
        if args.backend == "tensorrt" and args.cache_dir is None:
            args.cache_dir = Path(stack.enter_context(TemporaryDirectory()))
        options = dict(model_dir=args.model_dir, width=w, height=h, backend=args.backend,
                       acceleration=args.acceleration, cache_dir=args.cache_dir)
        # Compile MIGraphX only once, and compare its outputs with independent CPU inference.
        ref_options = dict(options, backend="cpu", cache_dir=None) if args.backend == "migraphx" else options
        info, expected = reference(images, ref_options)
        options.update(amd_ep_library=args.amd_ep_library, amd_device_id=args.amd_device_id,
                       amd_device_index=args.amd_device_index)
        begin = perf_counter()
        with Interpolator(**options) as rsb:
            initialized = perf_counter()
            check_target(rsb.info, args.backend)
            if rsb.info.graphs != info.graphs or rsb.info.padded_wh != info.padded_wh:
                raise RuntimeError(f"Runtime model or geometry differs from reference: {rsb.info}")
            if args.backend != "migraphx" and rsb.info != info:
                raise RuntimeError(f"Runtime differs from reference: {rsb.info}")
            report = dict(info=asdict(rsb.info), shape=images.shape, example=verify(rsb, images, expected))
            report["init_seconds"] = initialized - begin
            report["verify_seconds"] = perf_counter() - initialized
            if args.runs:
                report["host"] = [measure(rsb, images, args.runs, depth) for depth in (1, 2)]
    result = json.dumps(report, indent=2, default=str)
    print(result)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(result + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
