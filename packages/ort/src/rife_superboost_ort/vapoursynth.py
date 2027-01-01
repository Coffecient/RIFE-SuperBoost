# SPDX-License-Identifier: MIT
"""Public vapoursynth adapter."""

from ._video.vapoursynth import interleave_originals, interpolate_2x

__all__ = ["interleave_originals", "interpolate_2x"]
