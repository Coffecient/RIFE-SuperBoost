# RIFE-SuperBoost

[简体中文](README.zh-CN.md) · [Performance](#performance) · [Frontends](#frontends) · [Backends](#backends) · [Installation](#installation) · [Models](#models) · [Extending RSB](docs/extensions.zh-CN.md)

> Boost RIFE, boost your project.

RIFE-SuperBoost (RSB) is a video frame interpolation library built on ONNX Runtime and optimized for RIFE. Try a model in NumPy, then use it in OpenCV or VapourSynth. Switch backends or tune operators without rewriting the frontend.

- **Throughput:** RSB reuses features across adjacent frame pairs. CUDA and TensorRT can transfer frames asynchronously while inference runs.
- **Video integration:** NumPy, OpenCV, PyAV and VapourSynth, including Vulkan hardware frames on R83.
- **Models:** Install only the models you need. TensorRT selects optimized operators automatically.
- **Extensibility:** Add backends, models and custom operators.

RSB-ORT delivers the same throughput as connecting the frontend directly to TensorRT (see the [dev10 branch](https://github.com/Coffecient/RIFE-SuperBoost/tree/legacy/dev10)).

## Performance

RTX 4060 Laptop GPU · TensorRT 10.16.1 · Windows x64

| RIFE model | 1080p | 1440p |
|:-----------|------:|------:|
| 4.25 Scale8 (default) | 68.8 | 39.1 |
| 4.26 Scale8 | 68.6 | 39.6 |
| 4.25 | 74.0 | 41.2 |
| 4.26 | 73.4 | 41.2 |
| 4.25 Lite | 98.8 | 55.7 |

New frames per second with two requests in flight, including transfers from host memory and back.

[Run the benchmark on your GPU](docs/benchmarks.md#run-on-your-gpu) · [Test conditions and results](docs/benchmarks.md) · [Benchmark script](tools/check_ort_runtime.py)

## Frontends

| Frontend | Example |
|:---------|:--------|
| [NumPy](examples/ort_numpy.py) | Generate frames at several timestamps and inspect feature reuse. |
| [OpenCV](examples/ort_video.py) | Double the frame rate of a BGR video. |
| [PyAV](examples/ort_video.py) | Insert midpoints while preserving variable frame timing. |
| [VapourSynth](examples/ort_vapoursynth.vpy) | Double the frame rate in VSPipe or mpv. |
| [PotPlayer preview](docs/usage.zh-CN.md#potplayer-独立试播副本) | Drag a video onto a model launcher or try native 4K with 4.25 Lite. |
| [VapourSynth Vulkan](tools/ort_vs_gpu/README.zh-CN.md) | Pass GPU frames between VapourSynth R83 and CUDA on Windows x64. |

Pass `--pipelined` to the OpenCV and PyAV examples to submit the next frame pair before collecting the previous result.

[Add a frontend](docs/extend-frontend.zh-CN.md) · [Video integration guide](docs/usage.zh-CN.md#视频前端) (Chinese)

## Backends

| Backend | Install extra | Runtime option |
|:--------|:--------------|:---------------|
| CPU | `basic` | `backend="cpu"` |
| CUDA 13 | `cuda13` | `backend="cuda"` |
| TensorRT · CUDA 13 · Windows x64 | `tensorrt-cu13` | `backend="tensorrt"` |
| [MIGraphX](docs/migraphx.zh-CN.md) · Windows x64 (experimental) | `migraphx` | `backend="migraphx"` |

[Add a backend](docs/extend-backend.zh-CN.md) · [Asynchronous transfers](docs/extend-backend.zh-CN.md#异步提交与异步传输) · [Customize operators](docs/extend-model.zh-CN.md#自定义算子以-tensorrt-的-warpblend-为例) (Chinese)

## Installation

Use Python 3.11+ (3.12+ for VapourSynth). Install [`rsb` from PyPI](https://pypi.org/project/rsb/) and **combine frontends, backends and models with comma-separated extras**. Start with CPU inference and the default 4.25 Scale8 model:

```sh
python -m pip install "rsb[basic,model-425s8]"
```

`basic` includes the core, NumPy frontend and CPU inference. If you already have a model, install just `rsb[basic]`. To add OpenCV:

```sh
python -m pip install "rsb[basic,opencv,model-425s8]"
```

If your application already uses PyAV (`av>=19.1`), you can import `rsb.pyav` directly. Otherwise, append `"av>=19.1"` to the install command to use that adapter.

**Installing from GitHub:** If a model or backend is missing from PyPI, download its wheel from the [v0.1.0 release](https://github.com/Coffecient/RIFE-SuperBoost/releases/tag/v0.1.0). In the download directory, add `--find-links .` after `pip install`. For example, to use 4.25 Lite:

```sh
python -m pip install --find-links . "rsb[basic,model-425lite]"
```

### NumPy example

Generate two midpoints from three frames. The second request reuses B's features.

```python
import numpy as np
from rsb import Frame, Interpolator, installed_model

a, b, c = (Frame(i, np.full((3, 128, 128), value, dtype=np.float16))
           for i, value in enumerate((0.0, 0.5, 1.0)))
with Interpolator(installed_model(), width=128, height=128, backend="cpu") as rsb:
    ab = rsb.submit(a, b, 0.5)
    bc = rsb.submit(b, c, 0.5)
    first, second = ab.result(), bc.result()
    print(rsb.info.provider, first.shape, second.shape)
```

### CUDA 13 and TensorRT

For VapourSynth with CUDA 13, use the CUDA 13 build of ONNX Runtime GPU. PyPI provides it in version 1.32.0:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 "rsb[vapoursynth,cuda13,model-425s8]" "onnxruntime-gpu==1.32.0"
```

TensorRT includes CUDA 13 support. **No separate fusion bundle is needed.** The Windows x64 backend includes SM 89 operators and selects the graph and plugin automatically. TensorRT requires ORT GPU **1.26.0**. PyPI carries the CUDA 12 build of that version. Download the [TensorRT backend wheel](https://github.com/Coffecient/RIFE-SuperBoost/releases/download/v0.1.0/rsb_tensorrt_cu13-0.1.0-py3-none-win_amd64.whl). In the download directory, download the CUDA 13 build from Microsoft's index and pass its local path directly to pip:

```powershell
python -m pip download --no-deps --no-cache-dir --index-url https://pkgs.dev.azure.com/aiinfra/PublicPackages/_packaging/onnxruntime-cuda-13/pypi/simple/ "onnxruntime-gpu==1.26.0"
$tag = python -c "import sys; print('cp%d%d' % sys.version_info[:2])"
$ort = ".\onnxruntime_gpu-1.26.0-$tag-$tag-win_amd64.whl"
python -m pip install --find-links . --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.nvidia.com "$ort" "rsb[vapoursynth,tensorrt-cu13,model-425s8]"
$env:NVIDIA_TF32_OVERRIDE = '0'
```

Run the example in the same terminal with `backend="cuda"` or `backend="tensorrt"` instead of `backend="cpu"`. Set `cache_dir="./cache"` to reuse TensorRT engines. VapourSynth Vulkan frames also require the [R83 bridge plugin](tools/ort_vs_gpu/README.zh-CN.md#加载插件).

On Windows, use a separate environment for [MIGraphX](docs/migraphx.zh-CN.md), which requires ORT GPU 1.32 or later and cannot share TensorRT's 1.26.0 installation.

## Models

| Install extra | Model ID |
|:--------------|:---------|
| `model-425s8` | `4.25-scale8` (default) |
| `model-426s8` | `4.26-scale8` |
| `model-425lite` | `4.25-lite` |
| `model-425` | `4.25` |
| `model-426` | `4.26` |

Model wheels provide standard ONNX graphs. Install multiple models and switch with `installed_model("4.25-lite")`. Scale8 changes the first stage's scale without changing the weights.

[Usage guide](docs/usage.zh-CN.md) · [Extend models](docs/extend-model.zh-CN.md) (Chinese) · [MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
