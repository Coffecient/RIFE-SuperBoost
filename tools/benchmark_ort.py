# SPDX-License-Identifier: MIT
"""Synchronized ORT GPU microbenchmark: one new encoder result + one midpoint.

Repeat a fixed, already padded pair with the first feature cached. Host mode uses
NumPy feeds/results on both sessions. Device and graph modes keep all I/O on the
GPU; uploads, final readback and optional profiling are outside the measurements.
This is neither a playback benchmark nor an asynchronous throughput test.

After running tools/optimize/export_ort.py, compare --mode host, --mode device,
--mode device --specialize and --mode graph. For TensorRT, add --provider
tensorrt and optionally --trt-bin and --trt-cache. Set NVIDIA_TF32_OVERRIDE=0
before starting the process to disable TF32 in the TensorRT builder.
For TRT + Triton CUDA nodes, use --mode external-graph to capture on one
frontend stream instead of asking either EP to capture the other EP's work.
For the optional trt.plugins variant, use --trt-warp with --provider tensorrt.
"""

import argparse
from collections import Counter, defaultdict
import ctypes
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch  # Load CUDA and cuDNN DLLs before ONNX Runtime on Windows.
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"


def register_trt_warp(path):
    """Register before even the encoder: TRT EP caches its plugin domain on first use."""
    path = path.resolve(strict=True)
    library = ctypes.CDLL(str(path))
    register = library.rsb_register_trt_warp
    register.argtypes = []
    register.restype = ctypes.c_int
    if register() != 1:
        raise RuntimeError(f"Could not register TensorRT warp plugins from {path}")
    with path.open("rb") as stream:
        return library, hashlib.file_digest(stream, "sha256").hexdigest()


def model_hashes(folder, manifest=None):
    """Do not benchmark a stale or partially replaced export."""
    if manifest is None:
        manifest = json.loads((folder / "export.json").read_text(encoding="utf-8"))
    hashes = {}
    for role in ("encoder", "synthesis"):
        with (folder / f"{role}.onnx").open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != manifest["graphs"][role]["sha256"]:
            raise ValueError(f"{role}.onnx does not match export.json")
        hashes[role] = digest
    return hashes


def frames(args):
    if args.input:
        with np.load(args.input, allow_pickle=False) as data:
            a, b = data["image0"], data["image1"]
        if (a.ndim != 4 or a.shape[:2] != (1, 3) or a.shape != b.shape
                or a.dtype != np.float16 or b.dtype != np.float16):
            raise ValueError("expected matching float16 image0/image1 of shape [1,3,H,W]")
        h, w = a.shape[2:]
        if args.width not in (None, w) or args.height not in (None, h):
            raise ValueError("input size differs from the requested dimensions")
    else:
        w = 1920 if args.width is None else args.width
        h = 1080 if args.height is None else args.height
        rng = np.random.default_rng(args.seed)
        a, b = (rng.random((1, 3, h, w), dtype=np.float32).astype(np.float16) for _ in range(2))
    if min(w, h) < 1:
        raise ValueError("image dimensions must be positive")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("input contains non-finite pixels")
    pad = ((0, 0), (0, 0), (0, -h % 128), (0, -w % 128))
    images = [np.pad(np.ascontiguousarray(x), pad) for x in (a, b)]
    return (w, h), (*images, np.full((1, 1, 1, 1), 0.5, np.float32))


def trt_options(args, role, padded_wh):
    # This is TensorRT's permission to choose half tactics, not a request
    # to preserve the exact Cast boundaries in the original ONNX model.
    # With TRT 10 and overrides off, ORT 1.26.0 kept coarse012 (33/22),
    # but 1.32.0 built 55 Float convolutions. See microsoft/onnxruntime#34339.
    # Use a fresh cache and inspect the final layer I/O when changing ORT.
    allow_half = role == "synthesis" and args.trt_synthesis_fp16
    config = {
        "device_id": args.device, "trt_cuda_graph_enable": args.mode == "graph",
        "trt_max_workspace_size": 1 << 30, "trt_builder_optimization_level": 3,
        "trt_auxiliary_streams": 0, "trt_fp16_enable": allow_half,
        "trt_detailed_build_log": args.trt_verbose,
    }
    if getattr(args, "trt_share_context", False):
        config["trt_context_memory_sharing_enable"] = True
    if args.trt_cache:
        # ORT's model identifier alone does not describe free dimension overrides.
        width, height = padded_wh
        # Myelin also checks the override when loading a cached engine.
        tf32 = {"0": "off", "1": "on"}.get(os.environ.get("NVIDIA_TF32_OVERRIDE"), "default")
        shape = f"{width}x{height}" if args.specialize else "dynamic"
        key = f"{role}-{args.hashes[role][:16]}-{shape}-tf32-{tf32}"
        # A rebuilt plugin can change the embedded CUBIN without changing ONNX.
        if role == "synthesis" and getattr(args, "trt_warp_digest", None):
            key += f"-plugin-{args.trt_warp_digest[:16]}"
        if role == "synthesis" and getattr(args, "warp_function", False):
            # Same ONNX, but the CUDA registration changes the TRT partitions.
            key += "-cuda-warp" if args.triton_warp else "-inline"
        folder = args.trt_cache.resolve() / (key + "-auto-fp16" if allow_half else key)
        folder.mkdir(parents=True, exist_ok=True)
        config.update(trt_engine_cache_enable=True, trt_engine_cache_path=str(folder))
    return config


def session(args, role, padded_wh, profile=False):
    options = ort.SessionOptions()
    if getattr(args, "no_mem_pattern", False):
        options.enable_mem_pattern = False
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    warp = getattr(args, "triton_warp", None) if role == "synthesis" else None
    if warp:
        options.register_custom_ops_library(str(warp.resolve(strict=True)))
    if args.specialize:
        # Keep a dynamic ONNX file, but let ORT fold geometry for this session.
        for name, size in zip(("width", "height"), padded_wh):
            options.add_free_dimension_override_by_name(name, size)
    if profile:
        options.enable_profiling = True
        options.profile_file_prefix = str(args.profile_dir / f"{args.mode}-{role}")
    use_trt = getattr(args, "provider", "cuda") == "tensorrt"
    config = {"device_id": args.device, "use_tf32": 0,
              "enable_cuda_graph": int(args.mode == "graph" and not use_trt)}
    if getattr(args, "arena_same_as_requested", False):
        config["arena_extend_strategy"] = "kSameAsRequested"
    if args.prefer_nhwc:
        config["prefer_nhwc"] = 1
    if args.fuse_conv_bias:
        config["fuse_conv_bias"] = 1
    model = args.model_dir / f"{role}.onnx"
    providers = [(CUDA, config)]
    if use_trt:
        if args.trt_verbose:
            options.log_severity_level = 0
        trt_config = trt_options(args, role, padded_wh)
        # Without a DLL, the first TRT probe would otherwise try to resolve the
        # function call in a temporary graph before ORT can inline the body.
        if warp or (role == "synthesis" and getattr(args, "warp_function", False)):
            trt_config["trt_op_types_to_exclude"] = "FlowWarpPack"
        providers.insert(0, (TRT, trt_config))
    stream = getattr(args, "stream", None)
    if stream is not None:
        for _, settings in providers:
            settings["user_compute_stream"] = str(stream.cuda_stream)
    run = ort.InferenceSession(str(model), options, providers=providers, enable_fallback=False)
    for provider, required in providers:
        actual = run.get_provider_options().get(provider, {})
        # TRT EP takes Python bool options but reports them as "0"/"1".
        expected = {k: str(int(v)) if isinstance(v, bool) else str(v) for k, v in required.items()}
        if any(value != actual.get(key) for key, value in expected.items()):
            raise RuntimeError(f"{role}: required {provider} options {required}, got {actual}")
    return run


def assignment(run, warp_count=0):
    by_ep = defaultdict(Counter)
    for subgraph in run.get_provider_graph_assignment_info():
        by_ep[subgraph.ep_name].update(node.op_type for node in subgraph.get_nodes())
    if warp_count and by_ep[CUDA]["FlowWarpPack"] != warp_count:
        raise RuntimeError(f"Expected {warp_count} Triton nodes on CUDA, got {dict(by_ep)}")
    if TRT in run.get_providers() and warp_count:
        if (set(by_ep) != {TRT, CUDA} or by_ep[CUDA] != {"FlowWarpPack": warp_count}
                or by_ep[TRT]["Conv"] != 55):
            raise RuntimeError(f"Unexpected TRT/CUDA split: {dict(by_ep)}")
    elif TRT in run.get_providers():
        if set(by_ep) != {TRT}:
            raise RuntimeError(f"TensorRT did not take the whole graph: {dict(by_ep)}")
    elif not by_ep.get(CUDA):
        raise RuntimeError("no nodes assigned to CUDA")
    return by_ep


def bind(run, inputs, output):
    io = run.io_binding()
    for name, value in inputs.items():
        io.bind_ortvalue_input(name, value)
    io.bind_ortvalue_output(run.get_outputs()[0].name, output)
    return io


def capture(run, io, stream):
    """Capture a dedicated fixed-shape session; do not reuse it for other runs.

    ORT's arena owns temporary addresses recorded in the graph. Keep both
    session and binding alive, and never interleave other allocations on it.
    """
    options = ort.RunOptions()
    options.add_run_config_entry("disable_synchronize_execution_providers", "1")
    with torch.cuda.stream(stream):
        for _ in range(4):
            run.run_with_iobinding(io, options)
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            run.run_with_iobinding(io, options)

    def replay(_session=run, _binding=io):
        with torch.cuda.stream(stream):
            graph.replay()

    return replay


def prepare(args, encoder, synthesis, images):
    """Prime the cached endpoint separately; never capture its temporary binding."""
    a, b, t = images
    if args.mode == "host":
        fa = encoder.run(None, {"image": a})[0]
        feeds = {"image0": a, "image1": b, "feature0": fa, "timestep": t}

        def encode():
            feeds["feature1"] = encoder.run(None, {"image": b})[0]

        def synthesize():
            return synthesis.run(None, feeds)[0]
    else:
        a, b, t = (ort.OrtValue.ortvalue_from_numpy(x, "cuda", args.device) for x in images)
        shape = images[0].shape
        fshape = (1, 4, *shape[2:])
        fa, fb = (ort.OrtValue.ortvalue_from_shape_and_type(fshape, np.float32, "cuda", args.device)
                  for _ in range(2))
        output = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float16, "cuda", args.device)
        enc_io = bind(encoder, {"image": b}, fb)
        if TRT in encoder.get_providers() and args.mode == "graph":
            # TRT EP has one capture per session. Never capture the temporary
            # left-frame addresses, even if the first run triggers capture.
            b.update_inplace(images[0])
            encoder.run_with_iobinding(enc_io)
            torch.from_dlpack(fa).copy_(torch.from_dlpack(fb))
            torch.cuda.synchronize()
            b.update_inplace(images[1])
        else:
            prime = ort.RunOptions()
            prime.add_run_config_entry("gpu_graph_id", "-1")
            encoder.run_with_iobinding(bind(encoder, {"image": a}, fa), prime)
        syn_io = bind(synthesis, {"image0": a, "image1": b, "feature0": fa,
                                  "feature1": fb, "timestep": t}, output)
        if args.mode == "external-graph":
            # Prime both bindings before capturing either graph. Capture itself
            # records work without executing it.
            encoder.run_with_iobinding(enc_io)
            synthesis.run_with_iobinding(syn_io)
            torch.cuda.synchronize()
            replay_enc = capture(encoder, enc_io, args.stream)
            replay_syn = capture(synthesis, syn_io, args.stream)

            def replay_output():
                replay_syn()
                return output

            return replay_enc, replay_output

        def encode():
            encoder.run_with_iobinding(enc_io)

        def synthesize():
            synthesis.run_with_iobinding(syn_io)
            return output
    return encode, synthesize


def used_mib():
    free, total = torch.cuda.mem_get_info()
    return round((total - free) / 2**20, 2)


def measure(encode, synthesize):
    start = perf_counter()
    encode()
    torch.cuda.synchronize()
    middle = perf_counter()
    output = synthesize()
    torch.cuda.synchronize()
    end = perf_counter()
    return {"encoder": (middle - start) * 1000, "synthesis": (end - middle) * 1000,
            "total": (end - start) * 1000}, output


def benchmark(args, images, result):
    memory = result["device_used_mib"] = {"before_sessions": used_mib()}
    start = perf_counter()
    encoder = session(args, "encoder", result["padded_wh"])
    synthesis = session(args, "synthesis", result["padded_wh"])
    result["session_init_ms"] = (perf_counter() - start) * 1000
    result["cuda_options"] = synthesis.get_provider_options()[CUDA]
    if TRT in synthesis.get_providers():
        result["trt_options"] = {role: run.get_provider_options()[TRT]
                                 for role, run in (("encoder", encoder), ("synthesis", synthesis))}
    result["assigned_ops"] = {"encoder": assignment(encoder),
                              "synthesis": assignment(synthesis, getattr(args, "warp_count", 0))}
    if getattr(args, "trt_warp", None):
        ops = result["assigned_ops"]["synthesis"][TRT]
        triton = result["triton"]
        expected = Counter(triton.get("extra_plugins", []))
        expected.update(FlowWarpPack=len(triton["scales"]), Conv=55)
        if any(ops[name] != count for name, count in expected.items()):
            raise RuntimeError(f"Expected {dict(expected)} on TRT, got {ops}")
    if getattr(args, "warp_function", False) and not args.triton_warp:
        ops = sum(result["assigned_ops"]["synthesis"].values(), Counter())
        if ops["FlowWarpPack"] or ops["GridSample"] != 5:
            raise RuntimeError(f"Expected the standard ONNX function bodies, got {ops}")
    memory["after_sessions"] = used_mib()
    start = perf_counter()
    steps = prepare(args, encoder, synthesis, images)
    torch.cuda.synchronize()
    result["prepare_and_prime_ms"] = (perf_counter() - start) * 1000
    result["first_ms"], output = measure(*steps)
    for _ in range(args.warmup):
        measure(*steps)
    timings = []
    for _ in range(args.runs):
        sample, output = measure(*steps)
        timings.append(sample)
    memory["after_runs"] = used_mib()
    if getattr(args, "include_samples", False):
        result["samples_ms"] = timings
    result["steady_ms"] = {}
    for key in ("encoder", "synthesis", "total"):
        values = [sample[key] for sample in timings]
        result["steady_ms"][key] = {"mean": float(np.mean(values)), "min": min(values),
                                     "p50": float(np.median(values)), "p95": float(np.percentile(values, 95))}
    if args.mode != "host":
        output = output.numpy()
    if output.shape != images[0].shape or output.dtype != np.float16:
        raise RuntimeError(f"unexpected midpoint shape or dtype: {output.shape}, {output.dtype}")
    if not np.isfinite(output).all():
        raise RuntimeError("non-finite midpoint")
    result["output_sha256"] = hashlib.sha256(output.tobytes()).hexdigest()
    if args.save_output:
        args.save_output.parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.save_output, image0=images[0], image1=images[1], timestep=images[2], output=output)


def profile(args, images):
    """Separate sessions. ORT node events include priming, not all feed/fetch copies."""
    args.profile_dir.mkdir(parents=True, exist_ok=True)
    padded_wh = images[0].shape[2:][::-1]
    sessions = {role: session(args, role, padded_wh, True) for role in ("encoder", "synthesis")}
    steps = prepare(args, sessions["encoder"], sessions["synthesis"], images)
    measure(*steps)
    summary = {}
    for role, run in sessions.items():
        path = Path(run.end_profiling())
        events = json.loads(path.read_text(encoding="utf-8"))
        nodes = [e["args"] for e in events if e.get("cat") == "Node" and e.get("args", {}).get("provider")]
        summary[role] = {"trace": str(path), "node_events": Counter(n["provider"] for n in nodes),
                         "memcpy_node_events": Counter(n["op_name"] for n in nodes
                                                       if "Memcpy" in n.get("op_name", ""))}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=("cuda", "tensorrt"), default="cuda")
    parser.add_argument("--trt-bin", type=Path, help="TensorRT SDK DLL directory on Windows")
    warp = parser.add_mutually_exclusive_group()
    warp.add_argument("--triton-warp", type=Path, help="CUDA op DLL for prepare_ort.py variants")
    warp.add_argument("--trt-warp", type=Path, help="TRT plugin DLL for prepare_ort.py --trt-plugin")
    parser.add_argument("--arena-same-as-requested", action="store_true",
                        help="Grow the CUDA arena by the requested size instead of rounding up")
    parser.add_argument("--no-mem-pattern", action="store_true", help="Disable ORT memory pattern reuse")
    parser.add_argument("--trt-share-context", action="store_true",
                        help="Share TensorRT execution context memory across partitions within a session")
    parser.add_argument("--trt-cache", type=Path, help="Engine cache root for this ORT/GPU/driver/SDK combination")
    parser.add_argument("--trt-verbose", action="store_true", help="Log TRT build and cache diagnostics")
    parser.add_argument("--trt-synthesis-fp16", action="store_true",
                        help="Allow TRT to select FP16 across synthesis only; not strict coarse012")
    parser.add_argument("--mode", choices=("host", "device", "graph", "external-graph"), required=True)
    parser.add_argument("--specialize", action=argparse.BooleanOptionalAction,
                        help="Fix H/W at session creation (default for graph or TensorRT)")
    parser.add_argument("--prefer-nhwc", action="store_true", help="Ask ORT CUDA EP to prefer NHWC layouts")
    parser.add_argument("--fuse-conv-bias", action="store_true", help="Request CUDA EP convolution bias fusion")
    parser.add_argument("--model-dir", type=Path, default=ROOT / "build/ort/4.25-scale8")
    parser.add_argument("--width", type=int, help="Unpadded width (default 1920 or input width)")
    parser.add_argument("--height", type=int, help="Unpadded height (default 1080 or input height)")
    parser.add_argument("--input", type=Path, help="NPZ with unpadded image0/image1 NCHW float16")
    parser.add_argument("--seed", type=int, default=20261229)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--include-samples", action="store_true",
                        help="Include each measured pair in the JSON for tail latency and deadline analysis")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--save-output", type=Path, help="Save padded inputs, timestep and output as NPZ")
    parser.add_argument("--profile-dir", type=Path, help="Collect separate ORT traces after timing")
    args = parser.parse_args()
    use_trt = args.provider == "tensorrt"
    if not use_trt and (args.trt_bin or args.trt_cache or args.trt_verbose or args.trt_synthesis_fp16
                        or args.trt_share_context or args.trt_warp):
        parser.error("--trt-* options require --provider tensorrt")
    if use_trt and (args.prefer_nhwc or args.fuse_conv_bias):
        parser.error("--prefer-nhwc and --fuse-conv-bias are CUDA EP experiments")
    if args.specialize is None:
        args.specialize = args.mode in ("graph", "external-graph") or use_trt
    if args.mode == "external-graph" and not args.specialize:
        parser.error("external-graph requires a fixed session shape")
    if args.mode == "graph" and args.warmup < 2:
        parser.error("graph needs at least 2 warmups to exclude capture from steady-state timing")
    if args.warmup < 0 or args.runs < 1 or args.device < 0:
        parser.error("require warmup >= 0, runs >= 1 and device >= 0")
    tf32_override = os.environ.get("NVIDIA_TF32_OVERRIDE")
    result = {"mode": args.mode, "ort": ort.__version__, "device": args.device, "provider": args.provider,
              "use_tf32": None if use_trt and tf32_override != "0" else False,
              "nvidia_tf32_override": tf32_override,
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "warmup": args.warmup, "runs": args.runs, "model_dir": str(args.model_dir),
              "specialize": args.specialize,
              "memory_pattern": not args.no_mem_pattern,
              "prefer_nhwc": args.prefer_nhwc, "fuse_conv_bias": args.fuse_conv_bias,
              "input": str(args.input) if args.input else {"random_seed": args.seed},
              "scope": "fixed pair; cached feature0; encoder + midpoint; synchronized wall time",
              "memory_scope": "whole GPU snapshots, not process allocations or peak"}
    dll_directory = None
    try:
        if args.trt_bin:
            sdk = str(args.trt_bin.resolve(strict=True))
            dll_directory = os.add_dll_directory(sdk)
            os.environ["PATH"] = sdk + os.pathsep + os.environ["PATH"]
        if use_trt and TRT not in ort.get_available_providers():
            raise RuntimeError("ORT TensorrtExecutionProvider is unavailable")
        if CUDA not in ort.get_available_providers():
            raise RuntimeError("ORT CUDAExecutionProvider is unavailable")
        manifest = json.loads((args.model_dir / "export.json").read_text(encoding="utf-8"))
        args.hashes = result["graph_sha256"] = model_hashes(args.model_dir, manifest)
        triton = manifest.get("triton", {})
        args.warp_function = "function_branch_nodes" in triton
        torch.cuda.set_device(args.device)
        if args.triton_warp or args.trt_warp or args.mode == "external-graph":
            args.stream = torch.cuda.Stream(device=args.device)
        if triton:
            result["triton"] = triton
        if bool(args.trt_warp) != (triton.get("domain") == "trt.plugins"):
            raise ValueError("Use --trt-warp exactly with the trt.plugins model")
        if args.trt_warp:
            args.trt_library, args.trt_warp_digest = register_trt_warp(args.trt_warp)
            result["trt_warp_sha256"] = args.trt_warp_digest
        elif args.triton_warp:
            if not triton:
                raise ValueError("--triton-warp requires a CUDA-op or local-function model")
            args.warp_count = len(triton["scales"])
        result["gpu"] = torch.cuda.get_device_name()
        result["source_wh"], images = frames(args)
        h, w = images[0].shape[2:]
        result["padded_wh"] = (w, h)
        # Feed/fetch copies aren't necessarily graph nodes in an ORT trace.
        # Report logical CPU payload independently of physical PCIe traffic.
        rgb, feature = images[0].nbytes, 4 * h * w * np.dtype(np.float32).itemsize
        host = args.mode == "host"
        result["host_io_bytes_per_step"] = {
            "feeds": 3 * rgb + 2 * feature + images[2].nbytes if host else 0,
            "fetches": feature + rgb if host else 0,
        }
        benchmark(args, images, result)
        if args.profile_dir:
            result["profile"] = profile(args, images)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if dll_directory is not None:
            dll_directory.close()
    report = json.dumps(result, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(report + "\n", encoding="utf-8")
    print(report)
    return int("error" in result)


if __name__ == "__main__":
    sys.exit(main())
