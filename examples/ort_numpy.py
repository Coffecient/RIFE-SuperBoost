# SPDX-License-Identifier: MIT
"""Run the same three requests on CPU, CUDA, MIGraphX or the optional TensorRT fusion bundle."""

import argparse
from pathlib import Path

import numpy as np

from rife_superboost_ort import Frame, Interpolator


def three_frames(rsb, images, source="demo"):
    a, b, c = (Frame((source, i), pixels) for i, pixels in enumerate(images))
    early = rsb.interpolate(a, b, 0.25)
    late = rsb.submit(a, b, 0.75)
    mid = rsb.submit(b, c, 0.5)
    return early, late.result(), mid.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--acceleration", type=Path, help="Trusted TensorRT fusion bundle with native plugin")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "tensorrt", "migraphx", "standard", "m4"], default="auto")
    parser.add_argument("--frames", type=Path, help="Use first three frames from a float16 [N,3,H,W] .npy")
    args = parser.parse_args()
    if args.frames:
        images = np.load(args.frames, mmap_mode="r", allow_pickle=False)[:3]
    else:
        y, x = np.mgrid[:99, :201]
        a = np.stack((np.sin(x / 11), np.cos(y / 9), np.sin((x + y) / 15)))
        a = (a * 0.4 + 0.5).astype(np.float16)
        images = [np.roll(a, i * 5, axis=2) for i in range(3)]
    _, h, w = images[0].shape
    with Interpolator(args.model_dir, width=w, height=h, backend=args.backend,
                      acceleration=args.acceleration, cache_dir=args.cache_dir) as rsb:
        print(rsb.info)
        outputs = three_frames(rsb, images)
        for label, pixels in zip(("AB@0.25", "AB@0.75", "BC@0.5"), outputs):
            if not np.isfinite(pixels).all():
                raise ValueError(f"{label}: non-finite output")
            print(label, pixels.shape, pixels.dtype, "mean", pixels.mean(dtype=np.float32))
        print(rsb.stats)
        if (rsb.stats.encodes, rsb.stats.syntheses) != (3, 3):
            raise RuntimeError("Unexpected feature reuse")


if __name__ == "__main__":
    main()
