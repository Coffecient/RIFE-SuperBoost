# SPDX-License-Identifier: MIT
"""VapourSynth R83 Vulkan RGBH ↔ CUDA. Load the matching rsbgpu DLL first."""

from __future__ import annotations

import torch
import vapoursynth as vs

from ._pixels import CudaPixels
from ._runtime import Frame, Interpolator


class _Plane:
    """Borrowed linear CUDA mapping. Lifetime and synchronization belong to the VS bridge."""

    def __init__(self, ptr, pitch, height, width):
        self.__cuda_array_interface__ = {
            "version": 2, "shape": (height, width), "typestr": "<f2",
            "strides": (pitch, 2), "data": (ptr, False),
        }


def _planes(desc, height, width):
    # Do not let as_tensor silently cast or copy an output away from the VS allocation.
    if len(desc) != 6:
        raise ValueError("Invalid R83 RGBH plane descriptor")
    result = []
    for ptr, pitch in zip(desc[::2], desc[1::2], strict=True):
        if ptr <= 0 or ptr % 2 or pitch < width * 2 or pitch % 2:
            raise ValueError("Invalid R83 RGBH plane pointer or pitch")
        plane = torch.as_tensor(_Plane(ptr, pitch, height, width), device="cuda:0")
        if plane.data_ptr() != ptr or plane.stride() != (pitch // 2, 1):
            raise RuntimeError("CUDA did not wrap the exported plane in place")
        result.append(plane)
    return tuple(result)


def interpolate_2x(rsb: Interpolator, clip: vs.VideoNode, *, trace: bool = False) -> vs.VideoNode:
    """Return a lazy GPU node. Keep rsb exclusive to this graph and open until all requests drain."""
    if not isinstance(clip, vs.VideoNode):
        raise TypeError("Expected a VapourSynth VideoNode")
    if (not getattr(clip, "gpu_resident", False) or not clip.width or not clip.height
            or clip.format is None or clip.format.id != vs.RGBH):
        raise ValueError("A fixed-size R83 GPU RGBH clip is required")
    if rsb.info.execution != "cuda":
        raise ValueError("GPU frames require CUDA execution; select cuda or tensorrt explicitly")
    if not hasattr(vs.core, "rsbgpu"):
        raise RuntimeError("Load the R83 rsbgpu bridge with core.std.LoadPlugin first")
    namespace = object()
    h, w = clip.height, clip.width

    def midpoint(n, stream, left, right, out):
        # The native filter serializes midpoint calls. Waits on the two Vulkan
        # producers precede this callback; the release signal follows our copies.
        queue = torch.cuda.ExternalStream(stream, device=0)
        a = Frame((namespace, n), CudaPixels(_planes(left, h, w), queue))
        b = Frame((namespace, n + 1), CudaPixels(_planes(right, h, w), queue))
        target = _planes(out, h, w)
        with rsb.submit(a, b).device_result(queue) as rgb:
            for dst, src in zip(target, rgb, strict=True):
                dst.copy_(src, non_blocking=True)
        return 1

    return vs.core.rsbgpu.Interpolate(clip, callback=midpoint, trace=int(trace))
