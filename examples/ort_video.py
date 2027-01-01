# SPDX-License-Identifier: MIT
"""Double one SDR video track (no audio). OpenCV: CFR AVI. PyAV: CFR/VFR MP4."""

import argparse
from contextlib import ExitStack, closing, contextmanager
from pathlib import Path
from time import perf_counter

from rife_superboost_ort import Interpolator


@contextmanager
def opencv_io(source, target):
    import cv2
    from rife_superboost_ort.opencv import interpolate_2x

    cap = cv2.VideoCapture(str(source))
    try:
        width, height = (int(cap.get(key)) for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not width or not height or not fps > 0:
            raise ValueError("Expected a readable constant-rate video")
        if width % 2 or height % 2:
            raise ValueError("OpenCV VideoWriter can truncate odd sizes; use PyAV")
        writer = cv2.VideoWriter(str(target), cv2.VideoWriter_fourcc(*"FFV1"), 2 * fps, (width, height))
        try:
            if not writer.isOpened():
                raise RuntimeError("Could not open an FFV1 video writer")

            def read():
                while True:
                    ok, image = cap.read()
                    if not ok:
                        return
                    yield image

            yield width, height, interpolate_2x, read(), writer.write
        finally:
            writer.release()
    finally:
        cap.release()


@contextmanager
def pyav_io(source, target):
    import av
    from rife_superboost_ort.pyav import interpolate_2x

    with ExitStack() as stack:
        src = stack.enter_context(av.open(str(source)))
        video = src.streams.video[0]
        if not video.time_base:
            raise ValueError("Missing input time base")
        # MP4 edit lists otherwise round a nonzero starting PTS to milliseconds.
        tick = video.time_base / 2
        timescale = str(tick.denominator)
        dst = stack.enter_context(av.open(str(target), "w", format="mp4", options={
            "movie_timescale": timescale, "video_track_timescale": timescale,
        }))
        stream = dst.add_stream("libx264rgb", rate=2 * video.average_rate if video.average_rate else 48)
        stream.cctx.width, stream.cctx.height = video.cctx.width, video.cctx.height
        stream.cctx.pix_fmt = "rgb24"
        stream.cctx.options = {"crf": "0", "preset": "ultrafast", "tune": "zerolatency"}
        stream.time_base = stream.cctx.time_base = tick
        # Encoders can buffer frames and omit packet durations. Preserve the last
        # half-interval too; an average frame rate is not a VFR presentation clock.
        durations = {}

        def encode(frame):
            if frame is not None:
                durations[frame.pts] = frame.duration
            for packet in stream.encode(frame):
                packet.duration = durations.pop(packet.pts)
                dst.mux(packet)

        yield video.cctx.width, video.cctx.height, interpolate_2x, src.decode(video=0), encode
        encode(None)
        if durations:
            raise RuntimeError("Encoder did not return all submitted frames")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frontend", choices=("opencv", "pyav"))
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--pipelined", action="store_true", help="Submit the next pair before collecting this one")
    parser.add_argument("--backend", choices=("auto", "cpu", "cuda", "tensorrt", "migraphx"), default="auto")
    parser.add_argument("--acceleration", type=Path)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--amd-ep-library", type=Path, help="Trusted AMD EP library for --backend migraphx")
    device = parser.add_mutually_exclusive_group()
    device.add_argument("--amd-device-id", type=lambda value: int(value, 0), help="AMD PCI device ID, e.g. 0x1900")
    device.add_argument("--amd-device-index", type=int, help="Zero-based index among this EP's AMD GPUs")
    args = parser.parse_args()
    amd_options = (args.amd_ep_library, args.amd_device_id, args.amd_device_index)
    if args.backend != "migraphx" and any(value is not None for value in amd_options):
        parser.error("AMD options require --backend migraphx")
    if args.target.exists():
        parser.error("Choose a new output path")
    suffix = ".avi" if args.frontend == "opencv" else ".mp4"
    if args.target.suffix.lower() != suffix:
        parser.error(f"Expected a {suffix} output path for {args.frontend}")
    open_video = opencv_io if args.frontend == "opencv" else pyav_io
    with ExitStack() as stack:
        w, h, interpolate, frames, write = stack.enter_context(open_video(args.source, args.target))
        rsb = stack.enter_context(Interpolator(args.model_dir, width=w, height=h, backend=args.backend,
                                               acceleration=args.acceleration, cache_dir=args.cache_dir,
                                               amd_ep_library=args.amd_ep_library, amd_device_id=args.amd_device_id,
                                               amd_device_index=args.amd_device_index))
        print(rsb.info.provider, rsb.info.fallback_reason or "")
        if args.backend == "migraphx":
            print(rsb.info.device_name, rsb.info.amd_ep_library)
        start = perf_counter()
        count = 0
        with closing(interpolate(rsb, frames, pipelined=args.pipelined)) as outputs:
            for image in outputs:
                write(image)
                count += 1
        if not count:
            raise ValueError("No decodable video frames")
    print(f"{count} frames in {perf_counter() - start:.3f} s", rsb.stats)


if __name__ == "__main__":
    main()
