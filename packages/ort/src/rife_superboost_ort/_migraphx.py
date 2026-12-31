# SPDX-License-Identifier: MIT
"""Optional MIGraphX ORT plugins. Do not import or discover devices on the default path."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import onnxruntime as ort

from ._host import HostBackend


AMDGPU = "AMDGPUExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
_registration_lock = Lock()


def _winml_library() -> Path:
    """Locate the current user's installed Windows ML AMD GPU EP, without touching PATH."""
    import ctypes as c

    family = "MicrosoftCorporationII.WinML.AMD.GPU.EP.1.8_8wekyb3d8bbwe"
    kernel = c.WinDLL("kernel32")
    count, size = c.c_uint(), c.c_uint()
    status = kernel.GetPackagesByPackageFamily(family, c.byref(count), None, c.byref(size), None)
    if status not in (0, 122):  # ERROR_INSUFFICIENT_BUFFER
        raise c.WinError(status)
    if count.value:
        names = (c.c_wchar_p * count.value)()
        buf = c.create_unicode_buffer(size.value)
        status = kernel.GetPackagesByPackageFamily(family, c.byref(count), names, c.byref(size), buf)
        if status:
            raise c.WinError(status)
        for name in names[:count.value]:
            path = c.create_unicode_buffer(32768)
            length = c.c_uint(len(path))
            if kernel.GetPackagePathByFullName(name, c.byref(length), path) == 0:
                dll = Path(path.value) / "ExecutionProvider" / "amdgpu-ep.dll"
                if dll.is_file():
                    return dll
    raise RuntimeError("Windows ML AMD GPU EP not found; install it or register the AMDGPU plugin with ORT")


def _linux_library() -> Path:
    try:
        import onnxruntime_ep_migraphx as plugin
    except ImportError as exc:
        raise RuntimeError("Install the matching ROCm onnxruntime-ep-migraphx plugin and migraphx-libs") from exc
    names, paths = plugin.get_ep_names(), plugin.get_library_paths()
    if len(names) != len(paths) or MIGRAPHX not in names:
        raise RuntimeError(f"onnxruntime-ep-migraphx did not provide a library for {MIGRAPHX}")
    return Path(paths[names.index(MIGRAPHX)])


def select_device():
    """Reuse an existing registration. ORT owns the plugin for the lifetime of this process."""
    if sys.platform == "win32":
        provider, discover = AMDGPU, _winml_library
    elif sys.platform == "linux":
        provider, discover = MIGRAPHX, _linux_library
    else:
        raise RuntimeError("The experimental MIGraphX backend requires Windows or Linux")
    with _registration_lock:
        if provider not in ort.get_available_providers():
            ort.register_execution_provider_library(provider, str(discover()))
        devices = [ep for ep in ort.get_ep_devices() if ep.ep_name == provider
                   and ep.device.type == ort.OrtHardwareDeviceType.GPU and ep.device.vendor_id == 0x1002]
    if not devices:
        raise RuntimeError(f"No AMD GPU exposed by {provider}")
    # Prefer a discrete adapter if the platform identifies one. Keep both graphs on this device.
    return next((ep for ep in devices if ep.device.metadata.get("Discrete") == "1"), devices[0])


def provider_options(device, graphs, role, padded, cache_dir):
    # Compile for the actual inputs on the first Run. Eager compilation can build a
    # second, unused synthesis program even when ORT has fixed both dimensions.
    config = {"precompile_at_load": "0"}
    # Only the umbrella EP needs routing; the Linux plugin already is MIGraphX.
    if device.ep_name == AMDGPU:
        config["profile"] = "migraphx"
    if cache_dir is not None:
        # The EP keys its compiled programs internally. Also separate our graph versions,
        # plugin installations and hardware so a shared root isn't a portable binary cache.
        env = (sys.platform, ort.__version__, device.ep_name, device.device.device_id,
               device.ep_metadata.get("library_path"), device.ep_metadata.get("version"))
        tag = hashlib.sha256(repr(env).encode()).hexdigest()[:16]
        graph = graphs.encoder_sha256 if role == "encoder" else graphs.synthesis_sha256
        cache = Path(cache_dir).resolve() / f"migraphx-{tag}" / f"{role}-{graph[:16]}-{padded[0]}x{padded[1]}"
        cache.mkdir(parents=True, exist_ok=True)
        config["cache_dir"] = str(cache)
    return config


class MIGraphXBackend(HostBackend):
    """Host at the public boundary; share ORT device allocations between the two graphs."""

    def __init__(self, sessions, shape, slots, depth):
        super().__init__(sessions, shape, slots, depth)
        pw, ph = sessions.info.padded_wh
        memory = self._encoder.get_output_memory_infos()[0]
        if memory.device_vendor_id != 0x1002 or memory.device_mem_type != ort.OrtDeviceMemoryType.DEFAULT:
            raise RuntimeError("MIGraphX encoder did not expose AMD device memory")

        def allocate(channels, dtype):
            # A session-owned OrtValue cannot be bound to a second session.
            return ort.OrtValue.ortvalue_from_shape_and_type((1, channels, ph, pw), dtype, memory_info=memory)

        self._device_images = [allocate(3, np.float16) for _ in range(slots)]
        self._features = [allocate(4, np.float32) for _ in range(slots)]

    def _run(self, indices, left, right, t):
        # Synchronous on the ordered worker. Cache hits skip both upload and encoding.
        for slot in indices:
            image = self._device_images[slot]
            image.update_inplace(self._images[slot])
            io = self._encoder.io_binding()
            io.bind_ortvalue_input("image", image)
            io.bind_ortvalue_output("feature", self._features[slot])
            self._encoder.run_with_iobinding(io)

        io = self._synthesis.io_binding()
        for side, slot in enumerate((left, right)):
            io.bind_ortvalue_input(f"image{side}", self._device_images[slot])
            io.bind_ortvalue_input(f"feature{side}", self._features[slot])
        io.bind_cpu_input("timestep", np.full((1, 1, 1, 1), t, np.float32))
        io.bind_output("output", "cpu")
        self._synthesis.run_with_iobinding(io)
        return io.get_outputs()[0].numpy()
