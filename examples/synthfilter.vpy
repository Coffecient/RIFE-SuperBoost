# SPDX-License-Identifier: MIT
"""SynthFilter/PotPlayer entry for the RIFE-SuperBoost Scale8 coarse012 profile.

VpsFilterSource and VpsFilterSourcePath are supplied by SynthFilter.
Color conversion stays in VS/zimg. No legacy vsmlrt/native-lab bridge is used.
The backend shares dynamic plans across clips; max_height is only a resize cap.
The host must not autoload another, incompatible TensorRT before this script.
"""

import json
from pathlib import Path
import sys

import vapoursynth as vs

# RIFE_CONFIG_BEGIN
CONFIG = json.loads(r'''
{
  "package_dir": null,
  "model": "4.25-scale8",
  "multiplier": 2,
  "max_height": 1440,
  "device_id": 0,
  "precision": "coarse012",
  "rgb_format": "RGBH",
  "cache_slots": 3,
  "frame_cache_mib": 512,
  "workspace_mib": 1024,
  "build_feedback": "console",
  "use_cuda_graph": true,
  "lookahead": true,
  "cache_dir": null,
  "runtime_dir": null,
  "skip_prop": null,
  "matrix_override": null,
  "range_override": null
}
''')
# RIFE_CONFIG_END

core = vs.core


def _validate_config():
    """Validate frame negotiation settings before either the probe or actual path."""
    factor, cap = CONFIG["multiplier"], CONFIG["max_height"]
    if type(factor) is not int or not 1 <= factor <= 16:
        raise vs.Error("multiplier must be an integer in 1..16")
    if type(cap) is not int or cap < 0 or (cap and (cap < 32 or cap % 2)):
        raise vs.Error("max_height must be zero or an even integer >= 32")
    if CONFIG["rgb_format"] not in ("RGBH", "RGBS"):
        raise vs.Error("rgb_format must be RGBH or RGBS")
    if CONFIG["matrix_override"] is not None and (type(CONFIG["matrix_override"]) is not int or
                                                 CONFIG["matrix_override"] not in (1, 5, 6, 9, 10)):
        raise vs.Error("matrix_override must be null, 1, 5, 6, 9 or 10")
    if CONFIG["range_override"] is not None and (type(CONFIG["range_override"]) is not int or
                                                CONFIG["range_override"] not in (0, 1)):
        raise vs.Error("range_override must be null, 0 (full), or 1 (limited)")


def _limit_height(clip):
    """Args:
        clip: Constant-size source node; zero cap preserves its original dimensions.
    """
    cap = CONFIG["max_height"]
    if cap and clip.height > cap:
        width = max(32, round(clip.width * cap / clip.height / 2) * 2)
        clip = core.resize.Bicubic(clip, width=width, height=cap)
    return clip


def _load_backend():
    """Use the local data-wheel installation, or normal installed packages if null."""
    package_dir = CONFIG["package_dir"]
    folder = None
    if package_dir is not None:
        folder = Path(package_dir).expanduser().resolve()
        if not (folder / "rife_superboost/__init__.py").is_file():
            raise vs.Error(f"RIFE-SuperBoost package_dir is incomplete: {folder}")
        if str(folder) not in sys.path:
            sys.path.insert(0, str(folder))
    import rife_superboost
    from rife_superboost_tensorrt import TensorRT
    if folder is not None and not Path(rife_superboost.__file__).resolve().is_relative_to(folder):
        raise vs.Error("RIFE-SuperBoost was already imported from another installation; restart the player")
    backend = TensorRT(
        runtime_dir=CONFIG["runtime_dir"],
        cache_dir=CONFIG["cache_dir"],
        device=CONFIG["device_id"],
        workspace_mib=CONFIG["workspace_mib"],
        frame_cache_mib=CONFIG["frame_cache_mib"],
        cache_slots=CONFIG["cache_slots"],
        cuda_graph=CONFIG["use_cuda_graph"],
        lookahead=CONFIG["lookahead"],
        precision=CONFIG["precision"],
        build_feedback=CONFIG["build_feedback"],
    )
    from rife_superboost_tensorrt.synthfilter import Playback
    return Playback, backend


def rife(clip, playback, backend):
    """Args:
        clip: SynthFilter RGB/YUV source with stable format, size and CFR timing.
    """
    if clip.format is None or not clip.width or not clip.height:
        raise vs.Error("RIFE requires a constant-format, constant-size source")
    if clip.format.color_family not in (vs.RGB, vs.YUV):
        raise vs.Error("This player adapter accepts RGB or YUV sources")
    # Read source color tags before scaling; scaling must not alter fallback choice.
    is_rgb = clip.format.color_family == vs.RGB
    first_frame = clip.get_frame(0)
    props = first_frame.props
    matrix = CONFIG["matrix_override"]
    if not is_rgb and matrix is None:
        matrix = props.get("_Matrix")
        if matrix not in (1, 5, 6, 9, 10):
            matrix = 1 if clip.height > 576 else 6
    source_range = CONFIG["range_override"]
    if source_range is not None:
        # Public override keeps its documented legacy convention: 0=full, 1=limited.
        source_range = "full" if source_range == 0 else "limited"
    else:
        modern_range = props.get("_Range")
        if modern_range in (0, 1):
            # R79 _Range uses 0=limited, 1=full; _ColorRange uses the reverse.
            source_range = "limited" if modern_range == 0 else "full"
        else:
            legacy_range = props.get("_ColorRange")
            source_range = ("full" if legacy_range == 0 else "limited") if legacy_range in (0, 1) else ("full" if is_rgb else "limited")
    clip = _limit_height(clip)
    source_format = clip.format.id
    rgb_format = vs.RGBH if CONFIG["rgb_format"] == "RGBH" else vs.RGBS
    # Matrix/range conversion only: keep the source transfer and primaries.
    clip = core.resize.Bilinear(clip, format=rgb_format, range_in_s=source_range, range_s="full",
                               **({} if is_rgb else {"matrix_in": matrix}))
    clip = playback.interpolate(clip, model=CONFIG["model"], backend=backend,
                                factor=CONFIG["multiplier"], skip_prop=CONFIG["skip_prop"],
                                source_tagged="AVSF_SourceFrameNb" in props)
    return core.resize.Bilinear(clip, format=source_format, range_in_s="full", range_s=source_range,
                                **({} if is_rgb else {"matrix": matrix}))


_validate_config()
clip = VpsFilterSource  # type: ignore[name-defined]
# SynthFilter re-evaluates the same VSScript on seek. Drop the old graph,
# including its source references, before trying to reuse its GPU worker.
if 0 in vs.get_outputs():
    vs.clear_output(0)
Playback, backend = _load_backend()
if not isinstance(globals().get("_rsb_playback"), Playback):
    _rsb_playback = Playback()

if globals().get("VpsFilterSourcePath") or "_AbsoluteTime" in clip.get_frame(0).props:
    clip = rife(clip, _rsb_playback, backend)
else:
    # Auxiliary format negotiation: warm real bindings with synthetic data.
    clip = _limit_height(clip)
    if CONFIG["multiplier"] > 1 and clip.num_frames > 1:
        _rsb_playback.prime(backend, CONFIG["model"], clip.width, clip.height,
                            2 if CONFIG["rgb_format"] == "RGBH" else 4)
    clip = core.std.AssumeFPS(clip, fpsnum=clip.fps_num * CONFIG["multiplier"], fpsden=clip.fps_den)
clip.set_output()
