# SPDX-License-Identifier: MIT
"""PotPlayer + external SynthFilter, 2x Host playback via the isolated ORT launcher."""

import json
import os
from pathlib import Path
import sys
from time import perf_counter_ns, time
import traceback
import weakref

import vapoursynth as vs


def _log(event, **fields):
    path = os.environ.get("RSB_ORT_LOG")
    if path:
        row = dict(event=event, time=time(), pid=os.getpid(), **fields)
        with open(path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def _color(props, rgb, height):
    matrix = props.get("_Matrix")
    if matrix not in (1, 5, 6, 9, 10):
        matrix = 1 if height > 576 else 6
    # R79+ _Range and the legacy _ColorRange use opposite conventions.
    if props.get("_Range") in (0, 1):
        full = props["_Range"] == 1
    elif props.get("_ColorRange") in (0, 1):
        full = props["_ColorRange"] == 0
    else:
        full = rgb
    return matrix, "full" if full else "limited"


def _mark_flush(n, f):
    # On BeginFlush a tagged SynthFilter source can return untagged placeholders.
    # Mark those as zero-duration so the Host adapter never encodes either pair.
    if "AVSF_SourceFrameNb" in f.props:
        return f
    out = f.copy()
    out.props["_DurationNum"], out.props["_DurationDen"] = 0, 1
    return out


def _preroll(output, source, started):
    # Use the first real midpoint as warmup, before releasing frame 0.
    # A graph dependency lets the decoder supply frame 1 after evaluation.
    def release_first(n, f):
        _log("first_pair_ready", source=source, elapsed_ms=(perf_counter_ns() - started) / 1e6)
        return f[0]

    first = output[:1]
    start = vs.core.std.ModifyFrame(first, [first, output[1:2]], release_first)
    return start + output[1:]


def _build(previous):
    started = perf_counter_ns()
    clip = globals().get("VpsFilterSource")
    source = f"synthfilter-{started}"
    _log("load", host="synthfilter", source=source, python=sys.version.split()[0], vs=str(vs.__version__))
    if not isinstance(clip, vs.VideoNode) or not clip.width or not clip.height or not clip.format:
        raise vs.Error("Use external SynthFilter with a fixed-size VpsFilterSource")
    if clip.format.color_family not in (vs.YUV, vs.RGB) or getattr(clip, "gpu_resident", False):
        raise vs.Error("PotPlayer ORT requires Host YUV or RGB frames")
    if 0 in vs.get_outputs():
        vs.clear_output(0)

    height = clip.height
    fmt = clip.format
    rgb = fmt.color_family == vs.RGB
    # Read only the first frame: the decoder cannot supply the second until
    # evaluation returns. Use the original dimensions for SD/HD fallback.
    with clip.get_frame(0) as first:
        matrix, levels = _color(first.props, rgb, height)
        chroma = first.props.get("_ChromaLocation")
        tagged = "AVSF_SourceFrameNb" in first.props
        probe = not globals().get("VpsFilterSourcePath") and "_AbsoluteTime" not in first.props and not tagged
    # Negotiate the same dimensions for the probe and the live graph.
    native_4k = (os.environ.get("RSB_ORT_NATIVE_4K") == "1"
                 and clip.width <= 4096 and height <= 2160)
    if height > 1440 and not native_4k:
        align = max(2, 1 << fmt.subsampling_w)
        width = max(32, round(clip.width * 1440 / height / align) * align)
        clip = vs.core.resize.Bicubic(clip, width=width, height=1440)
    if probe:
        # Negotiate the same size, format and rate without loading ORT or Torch.
        if clip.fps_num:
            clip = vs.core.std.AssumeFPS(clip, fpsnum=2 * clip.fps_num, fpsden=clip.fps_den)
        clip.set_output()
        _log("probe", source=source, width=clip.width, height=clip.height, fps=str(clip.fps))
        return previous

    # A streaming host can advertise INT_MAX frames. Leave room for Interleave.
    if clip.num_frames > (2**31 - 1) // 2:
        clip = clip[:(2**31 - 1) // 2]
    root = Path(os.environ["RSB_ORT_ROOT"])
    src = root / "packages/ort/src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    backend = os.environ.get("RSB_ORT_BACKEND", "tensorrt")
    if backend in ("tensorrt", "cuda", "auto"):
        import torch  # Preload CUDA DLLs before ORT in the embedded interpreter.
    from rife_superboost_ort import Interpolator
    from rife_superboost_ort.vapoursynth import interleave_originals, interpolate_2x

    settings = dict(model_dir=os.environ["RSB_ORT_MODEL_DIR"], width=clip.width, height=clip.height,
                    backend=backend, acceleration=os.environ.get("RSB_ORT_ACCELERATION") or None,
                    cache_dir=os.environ.get("RSB_ORT_CACHE_DIR") or None)
    # Only retain an engine in this VSScript's globals. Its old graph owns the
    # trace callback until the last selector (including a late flush) is gone.
    # A fresh interpolate_2x call always uses a new frame identity namespace.
    idle = previous is not None and previous[2]() is None
    reuse = idle and previous[0] == settings
    if idle and not reuse:
        previous[1].close()
    _log("session", source=source, backend=backend, width=clip.width, height=clip.height,
         native_4k=native_4k,
         format=fmt.name, reused=reuse, imports_ms=(perf_counter_ns() - started) / 1e6)
    engine = previous[1] if reuse else Interpolator(**settings)
    provider = engine.info.provider
    count = 0

    def trace(event):
        nonlocal count
        if event["kind"] != "midpoint":
            return
        count += 1
        if count == 1 or count % 120 == 0:
            _log("first_midpoint" if count == 1 else "sample", source=source, provider=provider,
                 n=event["n"], count=count, ms=(event["collected_ns"] - event["entered_ns"]) / 1e6)

    if tagged:
        clip = vs.core.std.ModifyFrame(clip, clip, _mark_flush)
    planes = vs.core.resize.Bilinear(clip, format=vs.RGBH, range_in_s=levels, range_s="full",
                                     **({} if rgb else {"matrix_in": matrix}))
    doubled = interpolate_2x(engine, planes, source=source, trace=trace)
    color = {} if rgb else {"matrix": matrix}
    if not rgb and chroma in range(6):
        color["chromaloc"] = chroma
    output = vs.core.resize.Bilinear(doubled, format=fmt.id, range_in_s="full", range_s=levels,
                                     **color)
    output = interleave_originals(clip, output)
    if not reuse and clip.num_frames > 1:
        output = _preroll(output, source, started)
    output.set_output()
    _log("ready", host="synthfilter", source=source, model_id=engine.info.model_id,
         provider=provider, ort=engine.info.ort_version,
         fps=str(output.fps), reused=reuse, elapsed_ms=(perf_counter_ns() - started) / 1e6)
    return settings, engine, weakref.ref(trace)


try:
    _rsb_ort_state = _build(globals().pop("_rsb_ort_state", None))
except Exception:
    _log("error", traceback=traceback.format_exc())
    raise
