# SPDX-License-Identifier: MIT
"""Optional MIGraphX ORT plugins. Do not import or discover devices on the default path."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
from threading import Lock

import numpy as np
import onnxruntime as ort

from .host import HostBackend


AMDGPU = "AMDGPUExecutionProvider"
MIGRAPHX = "MIGraphXExecutionProvider"
_registration_lock = Lock()
_dll_directory = None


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


def select_device(library=None, device_id=None, device_index=None):
    """Reuse an existing registration. ORT owns the plugin for the lifetime of this process."""
    global _dll_directory
    if device_id is not None and device_index is not None:
        raise ValueError("Specify only one of amd_device_id and amd_device_index")
    if any(v is not None and (type(v) is not int or v < 0) for v in (device_id, device_index)):
        raise ValueError("AMD device selectors must be non-negative integers")
    if sys.platform == "win32":
        provider, discover = AMDGPU, _winml_library
    elif sys.platform == "linux":
        provider, discover = MIGRAPHX, _linux_library
    else:
        raise RuntimeError("The experimental MIGraphX backend requires Windows or Linux")
    path = Path(library).resolve(strict=True) if library is not None else None
    if path is not None and not path.is_file():
        raise ValueError(f"Expected an AMD EP library file: {path}")
    with _registration_lock:
        if provider not in ort.get_available_providers():
            plugin = path if path is not None else discover()
            # The compiler can load dependencies lazily on the first inference.
            directory = os.add_dll_directory(str(plugin.parent)) if path and sys.platform == "win32" else None
            try:
                ort.register_execution_provider_library(provider, str(plugin))
            except Exception:
                if directory is not None:
                    directory.close()
                raise
            _dll_directory = directory
        devices = [ep for ep in ort.get_ep_devices() if ep.ep_name == provider
                   and ep.device.type == ort.OrtHardwareDeviceType.GPU and ep.device.vendor_id == 0x1002]
    if not devices:
        raise RuntimeError(f"No AMD GPU exposed by {provider}")
    if path is not None and any(Path(ep.ep_metadata.get("library_path", "")).resolve() != path for ep in devices):
        raise RuntimeError(f"{provider} already registered from another library; start a new process for {path}")
    available = ", ".join(f"{i}: 0x{ep.device.device_id:04x} {ep.device.metadata.get('Description', '')}"
                          for i, ep in enumerate(devices))
    if device_index is not None:
        if device_index >= len(devices):
            raise ValueError(f"AMD device index {device_index} unavailable; available: {available}")
        return devices[device_index], device_index
    if device_id is not None:
        matches = [i for i, ep in enumerate(devices) if ep.device.device_id == device_id]
        if len(matches) != 1:
            raise ValueError(f"AMD device ID {device_id:#x} missing or ambiguous; use amd_device_index: {available}")
        return devices[matches[0]], matches[0]
    # Prefer a discrete adapter if the platform identifies one. Keep both graphs on this device.
    index = next((i for i, ep in enumerate(devices) if ep.device.metadata.get("Discrete") == "1"), 0)
    return devices[index], index


def driver_version(device):
    if sys.platform == "linux":
        # In-tree amdgpu follows the kernel; DKMS may have its own version.
        module = Path("/sys/module/amdgpu")
        parts = [os.uname().release]
        for name in ("version", "srcversion"):
            try:
                parts.append((module / name).read_text().strip())
            except OSError:
                continue
        return "/".join(parts)

    try:
        return _windows_driver_version(device.device.device_id)
    except OSError:
        # Hosts without registry access can still run without persistent caching.
        return None


def _windows_driver_version(device_id):
    import winreg

    display = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    prefix = f"PCI\\VEN_1002&DEV_{device_id:04X}"
    versions = set()
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, display) as root:
        for i in range(winreg.QueryInfoKey(root)[0]):
            name = winreg.EnumKey(root, i)
            if not name.isdecimal():
                continue
            with winreg.OpenKey(root, name) as adapter:
                try:
                    match = winreg.QueryValueEx(adapter, "MatchingDeviceId")[0]
                    if match.upper().startswith(prefix):
                        versions.add(winreg.QueryValueEx(adapter, "DriverVersion")[0])
                except FileNotFoundError:
                    continue
    # Same-model adapters can share a PCI ID. Invalidate on either driver changing.
    return ",".join(sorted(versions)) or None


def cache_root(device, index, driver, cache_dir):
    if cache_dir is None:
        return None
    if not driver:
        raise RuntimeError("Cannot identify the AMD driver; omit cache_dir to run without a persistent cache")
    library = device.ep_metadata.get("library_path")
    if not library:
        raise RuntimeError("Cannot identify the AMD EP library for persistent caching")
    # The EP ABI version alone is unchanged across some MIGraphX upgrades.
    path = Path(library)
    binaries = sorted(path.parent.glob("*.dll")) if sys.platform == "win32" else [path]
    files = []
    for binary in binaries:
        stat = binary.stat()
        files.append((binary.name, stat.st_size, stat.st_mtime_ns))
    env = (sys.platform, ort.__version__, device.ep_name, device.device.device_id, index,
           device.device.metadata.get("pci_bus_id"), driver, library, device.ep_metadata.get("version"), files)
    if sys.platform == "linux":
        from importlib.metadata import PackageNotFoundError, version

        try:
            compiler = version("migraphx-libs")
        except PackageNotFoundError:
            compiler = None
        env += (device.ep_metadata.get("arch"), compiler)
    tag = hashlib.sha256(repr(env).encode()).hexdigest()[:16]
    return Path(cache_dir).resolve() / f"migraphx-{tag}"


def provider_options(device, graphs, role, padded, cache_dir):
    # Compile for the actual inputs on the first Run. Eager compilation can build a
    # second, unused synthesis program even when ORT has fixed both dimensions.
    config = {"precompile_at_load": "0"}
    # Only the umbrella EP needs routing; the Linux plugin already is MIGraphX.
    if device.ep_name == AMDGPU:
        config["profile"] = "migraphx"
    if cache_dir is not None:
        graph = graphs.encoder_sha256 if role == "encoder" else graphs.synthesis_sha256
        cache = cache_dir / f"{role}-{graph[:16]}-{padded[0]}x{padded[1]}"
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
