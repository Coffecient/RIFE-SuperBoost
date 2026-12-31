# Triton AOT warp kernels and optional ORT TensorRT bundles

The standalone tests compare RGBH kernels against the [dev10 CUDA reference](reference/fusion.cu)
without a model, TensorRT, PyTorch or private fixtures. Only the tests compile
the reference. The [ORT runtime](../../packages/ort/README.zh-CN.md) can
load the [full TensorRT bundle](#build-the-optional-runtime-bundle); neither
standard ONNX nor the optional runtime bundle imports Triton at playback.

## Windows x64

Tested with CPython 3.13, [triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/),
MSVC 2022, CUDA 13.2 and an RTX 4060 Laptop GPU (SM 89). The Windows wheel is a
separate compiler distribution. Use a dedicated build environment; for example,
from the repository root:

~~~powershell
py -3.13 -m venv build/triton-compiler
& ./build/triton-compiler/Scripts/python.exe -m pip install triton-windows==3.9.0.post30
& ./build/triton-compiler/Scripts/python.exe -B tools/triton_warp/compile_aot.py --sm 89
& ./tools/triton_warp/test-aot.ps1
~~~

Choose the compute capability of the GPU under test, without a decimal point.
The AOT compiler targets one architecture at a time. It emits two CUBINs,
PTX and launch constants under `build/triton-warp`. Height and width are runtime
arguments, not part of the specialization. To test a new compiler version,
check the launch ABI as well as recompiling the kernels.

The test builds [test_aot.cu](test_aot.cu) with the CUDA reference,
loads the CUBINs using the CUDA Driver API and replays them through CUDA Graphs.
It compares every byte of both the FP32 accumulated flow and FP16 HWC8 output,
including padding. Cases cover zero, fractional and out-of-bounds motion, three
timesteps, and partial row tiles. A mismatch or failed launch exits nonzero.
The executable can also be rerun directly from the output folder without Python.

## Scope of the standalone dense test

- The original dense test covers [dense.py](dense.py) at 2→1 and 4→2,
  four features per frame and dense, non-initial flow updates. The full
  [fusion test](test_fusion.cu) also covers Lite's 8→4 and 4→1 transitions.
- Inputs are contiguous planar FP16 RGB and features, FP32 incoming flow,
  13-channel FP32 low-resolution state and a runtime FP32 scalar. All pointers
  must be 16-byte aligned. As in the native plugin, both spatial dimensions
  are bounded by 8192 and divisible by the previous scale.
- Both scales preserve the normalized coordinate path and explicit FP32 FMA
  order. Automatic contraction is disabled. The split between explicit FMA
  and separate multiply/add is part of the numerical contract.
- Only the kernel math is a candidate for reuse on other backends. The AOT
  target, binary format, launcher and reference test here are NVIDIA-specific.
  No AMD or Intel compatibility is claimed.

## Optional ONNX Runtime experiment

The [CUDA custom op](ort_warp.cpp) uses the ORT API table and the CUDA Driver
API, not the TensorRT plugin API. It launches embedded CUBINs on the stream
supplied by ORT. Use ORT GPU 1.26 or later and the **1.26** C/C++ headers for
this build. Compile on Windows from the repository root, with the same Triton
version as above:

~~~powershell
$include = "build/ort/m3/include"
New-Item -ItemType Directory -Force -Path $include | Out-Null
$url = "https://raw.githubusercontent.com/microsoft/onnxruntime/v1.26.0/include/onnxruntime/core/session"
foreach ($file in "onnxruntime_c_api.h", "onnxruntime_ep_c_api.h", "onnxruntime_cxx_api.h", "onnxruntime_cxx_inline.h", "onnxruntime_float16.h") {
    Invoke-WebRequest "$url/$file" -OutFile "$include/$file" -ErrorAction Stop
}
& ./build/triton-compiler/Scripts/python.exe -B tools/triton_warp/compile_aot.py --sm 89 --planar
& ./tools/triton_warp/test-aot.ps1 -OrtInclude $include
~~~

This also tests the 28-channel NCHW writes against the native CUDA output.
Use the ORT development environment, not the compiler environment, for the
following commands. Run [the portable exporter](../optimize/export_ort.py)
first. [prepare_ort.py](prepare_ort.py) checks the exact M1 export hash before
replacing named subgraphs; it does not modify the portable pair. The variants
are `last` (2→1), `both` (4→2 and 2→1, planar), and `nhwc` (both, with 32
explicit lanes, zero-padded Conv weights and ONNX transposes). The derived
graphs require the DLL, not a runtime Triton installation.

~~~powershell
& ./.venv/Scripts/python.exe -B tools/triton_warp/prepare_ort.py
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode device --specialize --provider cuda --model-dir build/ort/m3/models/both --triton-warp build/triton-warp/rsb_ort_warp.dll
~~~

For mixed TRT + CUDA EP, use `--provider tensorrt --mode external-graph` with
the appropriate `--trt-bin` and a fresh `--trt-cache`. Confirm the ORT build
preserves the graph's 33 FP32 / 22 FP16 convolution sequence (see
[ORT #34339](https://github.com/microsoft/onnxruntime/pull/34339)).
The TRT EP's built-in graph mode requires the whole graph on that EP. External
capture uses two dedicated sessions on a shared stream, with fixed shapes and
addresses. Do not run other requests on those sessions during replay.

### One graph with optional CUDA kernels

[prepare_functions.py](prepare_functions.py) wraps the two planar calls in a
model-local ONNX function. Its branches come from the M1 graph and are selected
by a constant scale attribute, not by overloaded function names. With the same
model directory, omit the DLL to use the function bodies or supply it to run
the two CUDA kernels:

~~~powershell
& ./.venv/Scripts/python.exe -B tools/triton_warp/prepare_functions.py
$model = "build/ort/m31/model"
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode device --specialize --model-dir $model
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode device --specialize --model-dir $model --triton-warp build/triton-warp/rsb_ort_warp.dll
~~~

For TRT EP, the benchmark excludes `FlowWarpPack` from the initial TRT probe
**even without the DLL**. Otherwise ORT 1.26 can fail before the function is
inlined. Once inlined, the standard body can run entirely on TRT. With the
CUDA DLL, use external capture instead. The two cases have separate synthesis
cache keys. For a CPU reference use M1, or first expand the local functions
with `onnx.inliner.inline_local_functions`: in the tested ORT CPU builds,
direct loading changed the precision of a LeakyRelu coefficient.

### Optional TensorRT adapter

[trt_warp.cpp](trt_warp.cpp) embeds both scales and both layouts in a TensorRT
10 V3 plugin. It does not create engines or own a TensorRT runtime. After
compiling with `--planar`, point `$sdk` at a TensorRT 10.16.1.11 SDK and use
an ORT GPU build with a compatible TRT EP. Set `$cache` to a dedicated cache
root for this GPU, driver, SDK and ORT build.

~~~powershell
& ./tools/triton_warp/build-trt.ps1 -TensorRTRoot $sdk
& ./.venv/Scripts/python.exe -B tools/triton_warp/prepare_ort.py --trt-plugin
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode graph --provider tensorrt --trt-bin "$sdk/bin" --trt-cache $cache --model-dir build/ort/m32/model --trt-warp build/triton-warp/rsb_trt_warp.dll
~~~

This variant has **no fallback body**. It uses `trt.plugins`, version 1,
namespace `rife_superboost`. The benchmark explicitly registers the DLL before
the first TRT session (including the encoder), keeps it loaded, and includes
its hash in the synthesis cache key. Merely loading the DLL is not registration.
Cached plans still need the plugin in a fresh process. Do not pass the ORT
CUDA-op DLL here. Use the M1 or local-function graph for a portable fallback.

For physical HWC8 writes, build the dual-layout plugin and request the HWC8
variant. Use a separate output directory to keep an existing planar-only DLL
and its cached plans intact:

~~~powershell
& ./tools/triton_warp/build-trt.ps1 -TensorRTRoot $sdk -OutputDir build/triton-warp/m33
& ./.venv/Scripts/python.exe -B tools/triton_warp/prepare_ort.py --trt-plugin --hwc8
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode graph --provider tensorrt --trt-bin "$sdk/bin" --trt-cache $cache --model-dir build/ort/m33/model --trt-warp build/triton-warp/m33/rsb_trt_warp.dll
~~~

Both TRT graphs keep the same logical NCHW shapes, FP16 convolution weights
and FP32 flow output. Only the two plugin `planar` attributes change. With
`planar=0`, output 0 uses `kHWC8`: 28 channels occupy 32 half lanes per pixel.
This is not the CUDA-op `nhwc` graph, which exposes all 32 channels to ONNX.
To verify direct consumption, inspect the final layers from a cold build with
`--trt-verbose`: the plugin and following convolution should share the same
`Half[1,28:8,...]` tensor with no reformat between them.

### Six fusion sites on five-stage Coarse012 models

The extended build uses the same two dense kernels and adds [coarse flow
updates and sparse packing](coarse.py), plus [first-stage packing and final
blending](ends.py). Compile the original `--planar` headers first. The extra
headers, CUBINs, native test and extended DLL go under `build/triton-warp/m4`;
they do not replace the dense-only DLL.

~~~powershell
& ./.venv/Scripts/python.exe -B tools/triton_warp/compile_aot.py --sm 89 --fusion
& ./tools/triton_warp/test-fusion.ps1
& ./tools/triton_warp/build-trt.ps1 -TensorRTRoot $sdk -Fusion
& ./.venv/Scripts/python.exe -B tools/triton_warp/prepare_m4.py
& ./.venv/Scripts/python.exe -B tools/benchmark_ort.py --mode device --specialize --provider tensorrt --trt-bin "$sdk/bin" --trt-cache $cache --model-dir build/ort/m4/models/full --trt-warp build/triton-warp/m4/rsb_trt_warp.dll
~~~

[prepare_m4.py](prepare_m4.py) derives four cumulative variants from the same
checked portable export. For Scale8, `w88` adds 8→8, `w84` adds 8→4, `stage` also replaces
the first pack, and `full` additionally fuses the final RGB blend. Each coarse
node launches two kernels on the caller's stream: update **all** FP32 flow
pixels, then sample only the central four positions per output pixel. The
first update ignores its scalar previous-flow placeholder. The equal-scale
state path preserves upsample-then-downsample, not an identity. The first
three blocks read FP32 features and FP32 NCHW packs; the last two retain
the original FP16 HWC8 interface. Only RGB storage is FP16 end to end.

| Model ID | StagePack | FP32 NCHW transitions | FP16 HWC8 transitions |
| --- | --- | --- | --- |
| `4.25-scale8`, `4.26-scale8` | 8 | 8→8, 8→4 | 4→2, 2→1 |
| `4.25`, `4.26` | 16 | 16→8, 8→4 | 4→2, 2→1 |
| `4.25-lite` | 32 | 32→16, 16→8 | 8→4, 4→1 |

All finish with WarpBlend. The original Scale8 graph, including the two
legacy coarse creator names, stays byte-identical. The additional CoarseWarp
creator uses `prev_scale`, `scale` and `first` to distinguish an initial
16→8 update from Lite's second update. Lite's FlowWarpPack nodes specify
`prev_scale` explicitly: 8→4 updates the **entire** flow before sampling the
four central pixels and 4→1 uses the quarter-resolution state. Do not use
the dense-only or experimental CUDA-op builds for Lite.

With the multi-scale DLL, TensorRT 10 may log `Attribute prev_scale not found`
when parsing a legacy 4→2 or 2→1 node. The creator explicitly defaults to
twice the requested scale for that two-field ABI. Lite never uses this
default. The unchanged Scale8 nodes also work with the original full DLL.

[test_fusion.cu](test_fusion.cu) compares each new operation against native
CUDA, including partial tiles and large displacements. Whole-model comparisons
must still check convolution precision, layout and visible output: rebuilding
an engine can change convolution tactics. These experimental ONNX files need
the extended adapter; keep the original standard ONNX for other providers.

### Build the optional runtime bundle

Use `--runtime` **instead of** `--output` to write only the six-site model
and its plugin. Build the DLL once per SM and reuse it for all five models.
For example, from the repository root with a TensorRT 10 SDK at `$sdk`,
using an isolated build root (avoid overwriting an existing Scale8 build):

~~~powershell
$aot = 'build/triton-warp/p0'
python tools/triton_warp/compile_aot.py --output-root $aot --sm 89 --planar
python tools/triton_warp/compile_aot.py --output-root $aot --sm 89 --fusion
& ./tools/triton_warp/test-aot.ps1 -BuildRoot $aot -Planar
& ./tools/triton_warp/test-fusion.ps1 -BuildRoot $aot
& ./tools/triton_warp/build-trt.ps1 -BuildRoot $aot -Fusion -TensorRTRoot $sdk

# Repeat for each desired model. Skip the first command if already exported.
$model = '4.25-lite'
python tools/optimize/export_ort.py --model $model --models-dir models
python tools/triton_warp/prepare_m4.py --source "build/ort/$model" --runtime "build/ort/trt-fused/$model" --build-root $aot --sm 89
~~~

The target directory contains the same two graphs, license and `export.json`
as `full`, plus `rsb_trt_warp.dll` and `plugin.json` (DLL SHA-256, SM,
`trt-fused`, TensorRT major 10 and the `multiscale` capability). The [runtime](../../packages/ort/README.zh-CN.md)
also accepts the original `m4-full` manifest. The default DLL is
`build/triton-warp/m4/rsb_trt_warp.dll`; pass `--plugin PATH` for a custom
`-OutputDir` and `--build-root` for the corresponding AOT inputs. The packager
checks the requested SM (default 89) against the generated headers and all 19
CUBINs of the multi-scale build, then checks that the DLL embeds those exact
binaries. An older ten-kernel full build is only accepted for Scale8. Each
synthesis export must match its audited digest in [prepare_ort.py](prepare_ort.py);
review the cut points if the exporter changes. A dense-only DLL is
not interchangeable, even though it exports the same registration function.
Only package trusted builds. Keep the portable pair separately: without the
matching runtime and plugin, select the standard graphs before session creation.
