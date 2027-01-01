# SPDX-License-Identifier: MIT
"""Run the same three requests on CPU, CUDA, MIGraphX or the optional TensorRT fusion bundle."""

import argparse
from pathlib import Path

import numpy as np

from rife_superboost_ort import Frame, Interpolator, installed_model


def three_frames(rsb, images, source="demo"):
    a, b, c = (Frame((source, i), pixels) for i, pixels in enumerate(images))
    early = rsb.interpolate(a, b, 0.25)
    late = rsb.submit(a, b, 0.75)
    mid = rsb.submit(b, c, 0.5)
    return early, late.result(), mid.result()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model = parser.add_mutually_exclusive_group()
    model.add_argument("model_dir", nargs="?", type=Path, help="Local standard export directory")
    model.add_argument("--model", help="Installed model ID (default: 4.25-scale8)")
    parser.add_argument("--acceleration", type=Path, help="Trusted TensorRT fusion bundle with native plugin")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--backend", choices=["auto", "cpu", "cuda", "tensorrt", "migraphx", "standard", "m4"], default="auto")
    parser.add_argument("--amd-ep-library", type=Path, help="Trusted AMD EP library for --backend migraphx")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--amd-device-id", type=lambda value: int(value, 0), help="AMD PCI device ID, e.g. 0x1900")
    device.add_argument("--amd-device-index", type=int, help="Zero-based index among this EP's AMD GPUs")
    parser.add_argument("--frames", type=Path, help="Use first three frames from a float16 [N,3,H,W] .npy")
    args = parser.parse_args()
    if args.model_dir is None:
        try:
            args.model_dir = installed_model() if args.model is None else installed_model(args.model)
        except (ValueError, FileNotFoundError) as exc:
            parser.error(str(exc))
    amd_options = (args.amd_ep_library, args.amd_device_id, args.amd_device_index)
    if args.backend != "migraphx" and any(value is not None for value in amd_options):
        parser.error("AMD options require --backend migraphx")
    if args.frames:
        images = np.load(args.frames, mmap_mode="r", allow_pickle=False)[:3]
    else:
        y, x = np.mgrid[:99, :201]
        a = np.stack((np.sin(x / 11), np.cos(y / 9), np.sin((x + y) / 15)))
        a = (a * 0.4 + 0.5).astype(np.float16)
        images = [np.roll(a, i * 5, axis=2) for i in range(3)]
    _, h, w = images[0].shape
    with Interpolator(args.model_dir, width=w, height=h, backend=args.backend,
                      acceleration=args.acceleration, cache_dir=args.cache_dir,
                      amd_ep_library=args.amd_ep_library, amd_device_id=args.amd_device_id,
                      amd_device_index=args.amd_device_index) as rsb:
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
