# SPDX-License-Identifier: MIT
"""Windows TensorRT adapter for installed or explicitly supplied graph and plugin bundles."""

import ctypes
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from importlib.resources import files
import json
import os
from pathlib import Path
import shutil
from threading import Lock

import onnxruntime as ort

from ..models import Graphs, digest, load_graphs


# ORT snapshots the plugin domain on first TRT use. The registry retains native
# pointers even after sessions are destroyed, so never unload/swap their owner.
_registry_lock = Lock()
_registered = {}
_dll_dirs = []


def _register(path, sha):
    with _registry_lock:
        if sha in _registered:
            return
        if _registered:
            raise RuntimeError("Cannot switch TensorRT plugin builds in the same process")
        dll = ctypes.CDLL(str(path))
        register = dll.rsb_register_trt_warp
        register.argtypes = []
        register.restype = ctypes.c_int
        if register() != 1:
            raise RuntimeError("TensorRT rejected the fusion plugin creators")
        _registered[sha] = dll


@dataclass(frozen=True)
class Fusion:
    graphs: Graphs
    sha256: str
    sm: int
    version: int

    @property
    def precision(self):
        def describe(counts):
            return " + ".join(f"{n} {kind}" for n, kind in zip(counts, ("FP32", "FP16")) if n)

        spec = self.graphs.spec
        return (f"TRT 10 strongly typed, TF32 off; encoder {describe(spec.encoder_conv)}, "
                f"synthesis {describe(spec.synthesis_conv)} (layer I/O)")

    def options(self, role, padded, cache_dir):
        config = dict(trt_cuda_graph_enable=False, trt_max_workspace_size=1 << 30,
                      trt_builder_optimization_level=3, trt_auxiliary_streams=0,
                      trt_fp16_enable=False, trt_bf16_enable=False, trt_int8_enable=False)
        if cache_dir is not None:
            graph_hash = self.graphs.encoder_sha256 if role == "encoder" else self.graphs.synthesis_sha256
            key = f"{role}-{graph_hash[:16]}-{padded[0]}x{padded[1]}-tf32-off"
            if role == "synthesis":
                key += f"-plugin-{self.sha256[:16]}"
            env = f"ort-{ort.__version__}-trt-{self.version}-sm{self.sm}"
            cache = Path(cache_dir).resolve() / env / key
            cache.mkdir(parents=True, exist_ok=True)
            config.update(trt_engine_cache_enable=True, trt_engine_cache_path=str(cache))
        return config


def _device_sm():
    import torch

    major, minor = torch.cuda.get_device_capability(0)
    return major * 10 + minor


def _installed_bundle(model_id, sm):
    try:
        root = Path(str(files("rsb_tensorrt_cu13")))
    except ModuleNotFoundError as exc:
        raise RuntimeError("Install rsb[tensorrt-cu13] or pass an acceleration directory") from exc
    folder = root / f"sm{sm}"
    if not folder.is_dir():
        raise RuntimeError(f"The installed TensorRT backend does not support SM {sm}")
    return folder / model_id, folder


def _sdk_library():
    sdk = shutil.which("nvinfer_10.dll", mode=os.F_OK)
    if sdk:
        return sdk
    try:
        libs = distribution("tensorrt-cu13-libs")
    except PackageNotFoundError as exc:
        raise RuntimeError("Install tensorrt-cu13-libs or put the TensorRT 10 bin directory on PATH") from exc
    for file in libs.files or ():
        if file.name.lower() == "nvinfer_10.dll":
            path = Path(libs.locate_file(file)).resolve()
            _dll_dirs.append(os.add_dll_directory(str(path.parent)))
            return str(path)
    raise RuntimeError("No nvinfer_10.dll in the installed TensorRT libraries")


def prepare_fusion(standard, padded, acceleration) -> Fusion:
    # ORT 1.32 with TRT 10 rebuilt the last 22 convolutions as float (#34339).
    if ort.__version__ != "1.26.0":
        raise RuntimeError(f"Unverified TRT 10 precision with ORT {ort.__version__}; use ORT 1.26.0")
    if acceleration is None and not str(ort.cuda_version).startswith("13."):
        raise RuntimeError("The installed TensorRT backend requires the CUDA 13 build of ORT GPU 1.26.0")
    if os.environ.get("NVIDIA_TF32_OVERRIDE") != "0":
        raise RuntimeError("Set NVIDIA_TF32_OVERRIDE=0 before starting the TensorRT fusion process")
    if max(padded) > 8192:
        raise ValueError("TensorRT fusion supports padded dimensions up to 8192")
    if acceleration is None:
        sm = _device_sm()
        graph_dir, plugin_dir = _installed_bundle(standard.spec.model_id, sm)
    else:
        graph_dir = plugin_dir = Path(acceleration).resolve()
    graphs = load_graphs(graph_dir, standard)
    plugin = json.loads((plugin_dir / "plugin.json").read_text(encoding="utf-8"))
    path = plugin_dir / "rsb_trt_warp.dll"
    sha = digest(path)
    if plugin["variant"] not in ("trt-fused", "m4-full") or plugin["trt_major"] != 10 or plugin["sha256"] != sha:
        raise ValueError("TensorRT fusion plugin or its manifest does not match the full TRT 10 build")
    # Reject a matching legacy DLL + manifest *before* registering its creators.
    # Registration is process-wide and cannot be switched to another build.
    if "CoarseWarp" in graphs.spec.fusions and plugin.get("multiscale") is not True:
        raise ValueError(f"{graphs.spec.model_id} requires a multi-scale TensorRT fusion plugin")

    if acceleration is not None:
        sm = _device_sm()
    if plugin["sm"] != sm:
        raise RuntimeError(f"Expected SM {sm}, plugin targets SM {plugin['sm']}")
    trt = ctypes.CDLL(_sdk_library())
    version = trt.getInferLibVersion()
    if version != 101601:
        raise RuntimeError(f"Unverified TensorRT version {version}; use 10.16.1")
    _register(path, sha)
    return Fusion(graphs, sha, sm, version)
