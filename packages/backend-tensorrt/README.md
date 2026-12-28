# rife-superboost-tensorrt-cu13

Optional Windows x64 backend for RIFE-SuperBoost. Uses TensorRT **10.16.1.11**,
CUDA 13.2 static runtime, and a native out-of-process engine builder. Neither
TensorRT Python bindings nor a local compiler is required to use an installed
wheel. Select it with `backend="tensorrt-cu13"`. Use only one NVIDIA TensorRT
runtime variant per environment. The native DLL and builder are private to this package.

Development revision `0.1.0.dev7` adds prepared sampling/HWC8 fusions, direct
cache-slot bindings, precision-matched RGB/features and a bounded Graph LRU.
RGBH selects Half RGB storage and RGBS retains Float storage automatically;
geometry and protected residual arithmetic remain Float. Set `fused=False`
for the prepared portable graph control. No ONNX is rewritten during playback.

### Buffered playback

For sequential 2× interpolation, `lookahead=True` (the default) can run the
next midpoint while the current one is being delivered. TensorRT still uses
one compute stream and no auxiliary streams. Upload and download have their
own streams, with two result buffers and at most one pending midpoint.

```python
from rife_superboost import interpolate
from rife_superboost_tensorrt import TensorRT

backend = TensorRT(encoding_cache=True, cache_slots=3, frame_cache_mib=512,
                   cuda_graph=True, lookahead=True)
out = interpolate(rgb, backend=backend, model="4.25", factor=2)
```

The filter only observes input frames already requested by VapourSynth. It
does not pull another frame or wait for the decoder to supply one. A player
that prefetches several outputs can benefit; synchronous single-frame pulls
may not. The source observer holds up to four frame references. Use
`lookahead=False` to disable it and the extra transfer staging.

Both the slot count and byte budget must fit three padded RGB/feature frames.
Two slots still work synchronously. Other factors, uncached sessions and full
engines keep the ordinary path. Skips and nonsequential requests never use a
mismatched result. Reset and close drain pending work. When CUDA Graph is
enabled, new graph captures are left to demanded requests, not speculation.

For direct session diagnostics, `statistics()` includes `prefetched`,
`prefetch_hits`, `prefetch_discards` and `prefetch_pending` (0 or 1).
Requested inferences and skips count deliveries, while cache counters include
work done for a prediction even if later discarded. `last_gpu_ms` is not
end-to-end playback latency. Rebuild the native runtime and install matching
core and backend packages together (private ABI 4).

#### SynthFilter script reloads

SynthFilter re-evaluates its VPY on seek and restarts source IDs at zero.
Keep a `rife_superboost_tensorrt.synthfilter.Playback` instance in each
VSScript's globals across evaluations. During auxiliary format negotiation,
call `player.prime(backend, model, width, height, sample_bytes)` with the
post-resize RGB dimensions and sample width. This warms the worker on blank
frames before playback. The main script takes that worker once; there is
no process-wide pool keeping GPU allocations alive after the scripts close.

On each main evaluation, drop references to the old output (including
`vs.clear_output(0)` if present), then call
`player.interpolate(rgb, backend=backend, model=model, source_tagged=tagged)`.
Set `tagged` only if the real source carries `AVSF_SourceFrameNb` and the
conversion preserves it. Untagged placeholders then signal a flush, not new
work. A fresh graph discards the old prediction and frame identities while
reusing compatible contexts and CUDA graphs. Only this adapter holds the
first 2× original until its midpoint is ready; it does not change timestamps
or request frame 1 synchronously while the decoder is loading the script.

Cold builds display an independent native progress window by default, including
actual TensorRT phases, elapsed time and the log path. Closing this window does
not cancel the host. Valid cache hits open no window. Use
`TensorRT(build_feedback="log")` for headless developer jobs.

The pinned dependency `tensorrt-cu13-libs==10.16.1.11` is published by NVIDIA at
<https://pypi.nvidia.com>. Its Windows wheel is approximately 1.91 GB compressed;
allow additional space for installation and per-device engine caches. Normal
pip installation may retrieve it through NVIDIA's PyPI stub. Adding NVIDIA's
index selects its prebuilt wheel directly. No NVIDIA DLLs are repackaged under
the project's MIT license.

```python
from rife_superboost_tensorrt import TensorRT

backend = TensorRT(precision="fp16")  # Locate the installed NVIDIA library wheel.
# Alternatively, supply an exact compatible NVIDIA runtime directory explicitly.
backend_fp32 = TensorRT(runtime_dir=r"C:\NVIDIA\TensorRT-10.16.1.11\bin", precision="fp32")
```

GPU DLLs are loaded lazily by absolute path, without importing `tensorrt_libs`
or changing global PATH. Same-name incompatible loaded DLLs raise an explicit
conflict. Restart the host after updating native libraries. NVIDIA CUDA notices
for the statically linked runtime are included in `licenses/`.

Validated device: RTX 4060 Laptop, SM89. Other SM75+ targets are build candidates,
not validated support claims. YUV conversion and additional backends are not
implemented. This local development version has not been published to PyPI.
