# SPDX-License-Identifier: MIT
"""VSPipe demo, or an mpv vapoursynth filter for limited-range BT.709 YUV."""

import json
from pathlib import Path
from threading import Lock

import vapoursynth as vs

from rife_superboost_ort import Interpolator
from rife_superboost_ort.vapoursynth import interleave_originals, interpolate_2x

core = vs.core
video = globals().get("video_in")  # mpv injects a lazy source; never read it during setup.
if video is None:
    # Replace with your own Host RGBH source when using VSPipe.
    rgb = core.std.BlankClip(width=320, height=180, format=vs.RGBH, length=8,
                             fpsnum=24, fpsden=1, color=[0.2, 0.5, 0.8])
else:
    rgb = core.resize.Bilinear(video, format=vs.RGBH, matrix_in_s="709", range_in_s="limited")

script = Path(__file__)
if not script.is_file():  # VSPipe may chdir to the script folder but keep a relative __file__.
    script = Path(script.name)
default_model = script.resolve().parents[1] / "build/ort/4.25-scale8"

trace = None
if globals().get("trace_path"):
    trace_file = Path(globals()["trace_path"])
    trace_lock = Lock()

    def trace(event):
        with trace_lock, trace_file.open("a", encoding="utf-8") as dst:
            dst.write(json.dumps(event) + "\n")


def optional_int(name):
    value = globals().get(name)
    return int(value, 0) if isinstance(value, (str, bytes)) else value


# The graph is lazy: keep the runtime alive until the host releases the script.
rsb = Interpolator(globals().get("model_dir", default_model), width=rgb.width, height=rgb.height,
                   backend=globals().get("backend", "cpu"), acceleration=globals().get("acceleration"),
                   cache_dir=globals().get("cache_dir"), amd_ep_library=globals().get("amd_ep_library"),
                   amd_device_id=optional_int("amd_device_id"), amd_device_index=optional_int("amd_device_index"))
out = interpolate_2x(rsb, rgb, source=globals().get("source"), trace=trace)
if video is not None:
    out = core.resize.Bilinear(out, format=video.format.id, matrix_s="709", range_s="limited")
    out = interleave_originals(video, out)
out.set_output()
