# SPDX-License-Identifier: MIT
"""Visible RGBH pixels. Importing the Host API must not require PyTorch."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import torch

HostPixels = np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray]


@dataclass(frozen=True, eq=False)
class CudaPixels:
    """CUDA:0 RGBH input and the stream that produces and recycles its contents."""

    data: torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    stream: torch.cuda.Stream

    def validate(self, shape: tuple[int, int, int]) -> None:
        import torch

        validate_stream(self.stream)
        if isinstance(self.data, tuple):
            if len(self.data) != 3:
                raise ValueError("Expected three RGBH planes")
            tensors, expected = self.data, shape[1:]
        else:
            tensors, expected = (self.data,), shape
        for tensor in tensors:
            if (not isinstance(tensor, torch.Tensor) or tensor.device != torch.device("cuda:0")
                    or tensor.dtype != torch.float16 or tensor.layout != torch.strided):
                raise TypeError("Expected strided float16 tensors on CUDA device 0")
            if tensor.shape != expected or tensor.stride(-1) != 1 or tensor.stride(-2) < shape[-1]:
                raise ValueError(f"Expected RGBH shape {expected}, packed pixels and positive row pitch")


def validate_stream(stream: torch.cuda.Stream) -> None:
    import torch

    if not isinstance(stream, torch.cuda.Stream) or stream.device != torch.device("cuda:0"):
        raise TypeError("Expected a torch.cuda.Stream on CUDA device 0")


def validate(pixels: HostPixels, shape: tuple[int, int, int], *, output=False) -> None:
    if isinstance(pixels, tuple):
        if len(pixels) != 3:
            raise ValueError("Expected three RGBH planes")
        arrays, expected = pixels, shape[1:]
    else:
        arrays, expected = (pixels,), shape
    for array in arrays:
        if not isinstance(array, np.ndarray) or array.dtype != np.float16:
            raise TypeError("Expected float16 NumPy RGBH pixels")
        if array.shape != expected:
            raise ValueError(f"Expected RGBH shape {expected}, got {array.shape}")
        if output and not array.flags.writeable:
            raise ValueError("Output array is read-only")


def copy_pixels(dst: HostPixels, src: HostPixels) -> None:
    if isinstance(dst, np.ndarray) and isinstance(src, np.ndarray):
        np.copyto(dst, src)
    else:
        for target, plane in zip(dst, src, strict=True):
            np.copyto(target, plane)
