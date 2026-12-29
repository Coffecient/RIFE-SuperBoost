# RIFE-SuperBoost model 4.25-scale8

Optional tuned inference profile using the original RIFE 4.25 weights from
hzwer/Practical-RIFE (MIT, Copyright (c) 2021 hzwer).

The five stage scale denominators are **8/8/4/2/1**. This changes the first stage
from the standard profile's 16. Right/bottom zero padding to alignment 128,
FP32 flow and sampling coordinates are retained. This
is an inference configuration, with unchanged learned weights.

The package contains FP16/FP32 portable split graphs and TensorRT fusion graphs
for RGBH/RGBS storage, sharing one FP32 weight file. Graphs are prepared before
distribution. Playback only loads assets and builds a separate engine cache.
The standard `4.25` model can be installed alongside this profile.

```python
output = interpolate(rgb, model="4.25-scale8", backend="tensorrt-cu13", factor=2)
```

For buffered playback, select the optional **coarse012** policy on the same
model. It reuses the FP32 encoder and keeps blocks 0–2 in FP32. Blocks 3–4
run in FP16, including their residuals. This policy needs the matching core,
TensorRT builder and model wheel; it never silently falls back to FP16.

```python
from rife_superboost import interpolate
from rife_superboost_tensorrt import TensorRT

backend = TensorRT(precision="coarse012", cache_slots=3, frame_cache_mib=512,
                   workspace_mib=1024, cuda_graph=True, lookahead=True)
output = interpolate(rgb, model="4.25-scale8", backend=backend, factor=2)
```

In a SynthFilter VPY using this model, set `"precision": "coarse012"`.
The default fused backend selects the IO layout from the VS format.
Return to `"fp16"` for the default policy. RGBH and
RGBS both have prepared layouts. Three RGBH/FP32-feature slots require
247.5 MiB at 2560×1440 or 525.94 MiB at native 3840×2160; at 4K use e.g.
640 MiB for lookahead. This budget excludes TensorRT and staging buffers.

Install the corresponding local `rife-superboost-model-425-scale8` wheel,
or select the core extra `model-425-scale8`. Requires RIFE-SuperBoost
`0.1.0.dev10`, VapourSynth and a compatible inference backend.
The wheel includes upstream attribution, pinned checkpoint identity and the
explicit inference profile. Local development release; not uploaded to PyPI.
