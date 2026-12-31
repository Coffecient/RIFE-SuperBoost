# SPDX-License-Identifier: MIT
"""Exercise CUDA input ownership and output leases against uncached ORT feed/fetch."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import numpy as np
import torch

from check_ort_runtime import frames, reference
from rife_superboost_ort import CudaPixels, Frame, Interpolator


def exercise(rsb, images, expected):
    # Each endpoint has a different producer. A is CHW, B/C are disjoint planes.
    producer, other, consumer = (torch.cuda.Stream(device=0) for _ in range(3))
    _, _, h, w = images.shape

    def make(index, stream):
        with torch.cuda.stream(stream):
            planes = torch.from_numpy(np.array(images[index])).to("cuda:0")
            if index == 0:
                data = torch.empty((3, h, w + 7), device="cuda:0", dtype=torch.float16)[:, :, :w]
            else:
                data = tuple(torch.empty((h, w + i + 1), device="cuda:0", dtype=torch.float16)[:, :w]
                             for i in range(3))
            for plane, src in zip(data, planes, strict=True):
                plane.copy_(src)
            return Frame(index, CudaPixels(data, stream))

    a, b = make(0, producer), make(1, other)
    first = rsb.submit(a, b, .25)
    # Overwrite the producer's storage immediately, then hit both cached snapshots.
    for frame in (a, b):
        with torch.cuda.stream(frame.pixels.stream):
            for plane in frame.pixels.data:
                plane.fill_(float("nan"))
    second = rsb.submit(a, b, .75)
    held = []
    with second.device_result(consumer) as late:
        if second.pending or torch.cuda.current_stream(0) != consumer:
            raise RuntimeError("Output still pending or wrong consumer stream")
        try:
            rsb.submit(a, b)
        except BufferError:
            pass
        else:
            raise RuntimeError("An active lease was overwritten")
        # Queue a slow consumer. A premature slot reuse can overwrite late before the clone.
        if hasattr(torch.cuda, "_sleep"):
            torch.cuda._sleep(50_000_000)
        held.append(late.clone())
    c = make(2, producer)
    middle = rsb.submit(b, c)
    with first.device_result(other) as early:
        held.append(early.clone())
    with middle.device_result(producer) as mid:
        held.append(mid.clone())
    work = asdict(rsb.stats)
    if work != dict(encodes=3, syntheses=3, hits=3):
        raise RuntimeError(f"Unexpected device work: {work}")
    # Mix both boundaries: read a cached device input to Host, then feed Host to a device lease.
    host = rsb.submit(a, b, .25).result()
    with rsb.submit(Frame("new-a", images[0]), Frame("new-b", images[1]), .75).device_result(other) as v:
        held.append(v.clone())
    rsb.close()  # must also fence outstanding consumer reads
    for tensor, index in zip(held, [1, 0, 2, 1], strict=True):
        np.testing.assert_array_equal(tensor.cpu().numpy().view(np.uint16), expected[index].view(np.uint16))
    np.testing.assert_array_equal(host.view(np.uint16), expected[0].view(np.uint16))
    return dict(work=work, comparisons=5, bitwise=True, consumer_delay=hasattr(torch.cuda, "_sleep"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--frames", type=Path)
    parser.add_argument("--acceleration", type=Path, help="Use TensorRT with this trusted bundle instead of CUDA EP")
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if args.acceleration and not args.cache_dir:
        parser.error("Pass --cache-dir to share the same TensorRT plans with the reference")
    images = frames(args.frames)
    _, _, h, w = images.shape
    options = dict(model_dir=args.model_dir, width=w, height=h, backend="tensorrt" if args.acceleration else "cuda",
                   acceleration=args.acceleration, cache_dir=args.cache_dir)
    info, expected = reference(images, options)
    with Interpolator(**options) as rsb:
        if rsb.info != info:
            raise RuntimeError("Runtime differs from reference")
        result = exercise(rsb, images, expected)
    data = json.dumps(dict(info=asdict(info), shape=images.shape, device=result), indent=2, default=str)
    if args.json:
        args.json.parent.mkdir(exist_ok=True, parents=True)
        args.json.write_text(data + "\n", encoding="utf-8")
    print(data)


if __name__ == "__main__":
    main()
