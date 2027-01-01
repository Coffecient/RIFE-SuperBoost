# SPDX-License-Identifier: MIT
"""Choose compatible graphs and providers before opening either ORT session."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from .models import Graphs, load_graphs

if TYPE_CHECKING:
    import onnxruntime as ort

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
TRT = "TensorrtExecutionProvider"


def _ort_version() -> str:
    import onnxruntime as ort
    return ort.__version__


@dataclass(frozen=True)
class RuntimeInfo:
    graphs: Graphs
    provider: str
    execution: Literal["cpu", "cuda", "migraphx"]
    padded_wh: tuple[int, int]
    execution_precision: str
    fallback_reason: str | None = None
    plugin_sha256: str | None = None
    ort_version: str = field(default_factory=_ort_version)
    frame_dtype: str = "float16"
    feature_dtype: str = "float32"
    device_name: str | None = None
    amd_ep_library: str | None = None
    amd_device_id: int | None = None
    amd_device_index: int | None = None
    amd_driver_version: str | None = None

    @property
    def graph_variant(self) -> str:
        return self.graphs.variant

    @property
    def variant(self) -> str:
        """Compatibility label for callers of the original NumPy preview."""
        return "m4" if self.graph_variant == "trt-fused" else self.graph_variant

    @property
    def model_id(self) -> str:
        return self.graphs.spec.model_id

    @property
    def precision(self) -> str:
        return self.graphs.spec.precision


@dataclass
class Sessions:
    info: RuntimeInfo
    encoder: ort.InferenceSession
    synthesis: ort.InferenceSession
    stream: object | None = None
    async_iobinding: bool = False


def _session(graphs, role, padded_wh, providers, *, ep_device=None):
    import onnxruntime as ort

    options = ort.SessionOptions()
    options.add_session_config_entry("session.record_ep_graph_assignment_info", "1")
    expected_ep = providers[0][0]
    if expected_ep == CPU:
        # Match the exporter's CPU reference, including its dynamic geometry.
        options.intra_op_num_threads = 4
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    else:
        for axis, value in zip(("width", "height"), padded_wh):
            options.add_free_dimension_override_by_name(axis, value)
    if ep_device is not None:
        # The plugin owns both complete graphs; don't spin up CPU worker pools per session.
        options.intra_op_num_threads = 1
        options.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        options.add_provider_for_devices([ep_device], providers[0][1])
    # Passing a providers list would replace the plugin device chosen by the V2 API.
    run = ort.InferenceSession(str(graphs.directory / f"{role}.onnx"), options,
                               providers=providers if ep_device is None else None, enable_fallback=False)
    run.disable_fallback()
    graphs.check_metadata(role, run.get_modelmeta().custom_metadata_map)
    names = (["image", "feature"] if role == "encoder" else
             ["image0", "image1", "feature0", "feature1", "timestep", "output"])
    io = run.get_inputs() + run.get_outputs()
    if [v.name for v in io] != names or any(
            v.type != ("tensor(float)" if v.name.startswith("feature") or v.name == "timestep"
                       else "tensor(float16)") for v in io):
        raise ValueError(f"{role}: incompatible RGBH / FP32 bindings")
    actual = run.get_provider_options()
    for ep, config in providers:
        # TRT takes Python booleans but reports "0"/"1" in its effective options.
        expected = {k: str(int(v)) if isinstance(v, bool) else str(v) for k, v in config.items()}
        if ep not in actual or not expected.items() <= actual[ep].items():
            raise RuntimeError(f"{role}: {ep} did not honor requested provider settings")
    assignment = run.get_provider_graph_assignment_info()
    if {part.ep_name for part in assignment} != {expected_ep}:
        raise RuntimeError(f"{role}: graph was not fully assigned to {expected_ep}")
    if expected_ep == TRT:
        graphs.check_partition(role, Counter(n.op_type for part in assignment for n in part.get_nodes()))
    return run


def _migraphx_sessions(standard, padded, cache_dir, library, device_id, device_index):
    from .backends.migraphx import cache_root, driver_version, provider_options, select_device

    device, index = select_device(library, device_id, device_index)
    driver = driver_version(device)
    cache = cache_root(device, index, driver, cache_dir)

    def create(role):
        config = provider_options(device, standard, role, padded, cache)
        return _session(standard, role, padded, [(device.ep_name, config)], ep_device=device)

    info = RuntimeInfo(standard, device.ep_name, "migraphx", padded,
                       "MIGraphX; standard graph types, not accumulator widths",
                       device_name=device.device.metadata.get("Description") or f"AMD 0x{device.device.device_id:04x}",
                       amd_ep_library=device.ep_metadata.get("library_path"), amd_device_id=device.device.device_id,
                       amd_device_index=index, amd_driver_version=driver)
    return Sessions(info, create("encoder"), create("synthesis"))


def _cuda_sessions(standard, padded, *, fused, acceleration, cache_dir):
    import onnxruntime as ort

    available = ort.get_available_providers()
    if CUDA not in available or (fused and TRT not in available):
        raise RuntimeError(f"Required {'TensorRT and CUDA EPs' if fused else 'CUDA EP'} unavailable")
    if fused:
        from .backends.tensorrt import prepare_fusion
        bundle = prepare_fusion(standard, padded, acceleration)
        graphs = bundle.graphs
    else:
        bundle = None
        graphs = standard

    import torch

    stream = torch.cuda.Stream(device=0)
    common = {"device_id": 0, "user_compute_stream": str(stream.cuda_stream)}
    cuda = dict(common, use_tf32=0, enable_cuda_graph=0)

    def create(role):
        providers = [(CUDA, cuda)]
        if bundle:
            providers.insert(0, (TRT, {**common, **bundle.options(role, padded, cache_dir)}))
        return _session(graphs, role, padded, providers)

    info = RuntimeInfo(graphs, TRT if bundle else CUDA, "cuda", padded,
                       bundle.precision if bundle else "CUDA EP, TF32 off; graph types, not accumulator widths",
                       plugin_sha256=bundle.sha256 if bundle else None)
    # The standalone CUDA EP in ORT 1.32 can abort on session destruction
    # with provider sync disabled, even after all CUDA events have completed.
    return Sessions(info, create("encoder"), create("synthesis"), stream, async_iobinding=info.provider == TRT)


def open_sessions(model_dir: str | Path, width: int, height: int, *, backend="auto",
                  acceleration=None, cache_dir=None, amd_ep_library=None, amd_device_id=None,
                  amd_device_index=None) -> Sessions:
    backend = {"standard": "cpu", "m4": "tensorrt"}.get(backend, backend)
    if backend not in ("auto", "cpu", "cuda", "tensorrt", "migraphx"):
        raise ValueError("backend must be auto, cpu, cuda, tensorrt or migraphx")
    if any(type(size) is not int or size <= 0 for size in (width, height)):
        raise ValueError("width and height must be positive integers")
    if backend != "migraphx" and any(v is not None for v in (amd_ep_library, amd_device_id, amd_device_index)):
        raise ValueError("AMD plugin and device options require backend='migraphx'")
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as exc:
        if exc.name != "onnxruntime":
            raise
        raise ImportError("Install rsb[basic] for CPU inference or select a backend extra") from exc
    standard = load_graphs(model_dir)
    padded = standard.spec.padded_wh(width, height)
    reason = None
    if backend == "migraphx":
        if acceleration is not None:
            raise ValueError("MIGraphX uses the standard graphs, not a TensorRT acceleration bundle")
        return _migraphx_sessions(standard, padded, cache_dir, amd_ep_library, amd_device_id, amd_device_index)
    if backend == "cuda":
        return _cuda_sessions(standard, padded, fused=False, acceleration=None, cache_dir=None)
    if backend == "tensorrt" or (backend == "auto" and acceleration is not None):
        try:
            return _cuda_sessions(standard, padded, fused=True, acceleration=acceleration, cache_dir=cache_dir)
        except Exception as exc:
            # ORT provider errors include several pybind exception types. Only
            # optional initialization may fall back, never a submitted request.
            if backend == "tensorrt":
                raise RuntimeError(f"TensorRT initialization failed: {exc}") from exc
            reason = f"{type(exc).__name__}: {exc}"
    if CPU not in ort.get_available_providers():
        raise RuntimeError(f"No CPU EP; TensorRT: {reason or 'not requested'}")
    info = RuntimeInfo(standard, CPU, "cpu", padded,
                       "RGBH, FP32 feature/time; CPU EP can promote FP16 convolutions to FP32", reason)
    return Sessions(info, *(_session(standard, role, padded, [(CPU, {})]) for role in ("encoder", "synthesis")))
