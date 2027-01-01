# RIFE-SuperBoost

[English](README.md) · [性能](#性能) · [前端](#前端) · [后端](#后端) · [安装](#安装) · [模型](#模型) · [扩展指南](docs/extensions.zh-CN.md)

> Boost RIFE, boost your project.

RIFE-SuperBoost（RSB）是一个基于 ONNX Runtime、针对 RIFE 深度优化的视频插帧库。你可以在 NumPy 中试验模型，再把它接入 OpenCV 或 VapourSynth。换后端或定制算子时，不必重写前端的插帧逻辑。

- **提高吞吐量**：相邻帧对复用共有帧的特征。CUDA 和 TensorRT 可以在推理时异步传输其他帧。
- **接入视频管线**：支持 NumPy、OpenCV、PyAV 和 VapourSynth，包括 R83 的 Vulkan 硬件帧。
- **按需选择模型**：只安装需要的模型，TensorRT 自动选用对应的优化算子。
- **方便扩展**：可接入新的推理后端、模型和自定义算子。

相比前端直接接入 TensorRT，RSB-ORT 没有吞吐损失（参考 [dev10 分支](https://github.com/Coffecient/RIFE-SuperBoost/tree/legacy/dev10)）。

## 性能

RTX 4060 Laptop GPU · TensorRT 10.16.1 · Windows x64

| RIFE 模型 | 1080p | 1440p |
|:----------|------:|------:|
| 4.25 Scale8（默认） | 68.8 | 39.1 |
| 4.26 Scale8 | 68.6 | 39.6 |
| 4.25 | 74.0 | 41.2 |
| 4.26 | 73.4 | 41.2 |
| 4.25 Lite | 98.8 | 55.7 |

每秒新生成的帧数，包含从普通内存上传和回读的时间。测试时同时保留两个插帧请求。

[在自己的机器上复测](docs/benchmarks.md#run-on-your-gpu) · [测试条件与结果](docs/benchmarks.md) · [测试脚本](tools/check_ort_runtime.py)

## 前端

| 前端 | 示例 |
|:-----|:-----|
| [NumPy](examples/ort_numpy.py) | 在一对源帧之间生成多张插帧，查看特征复用次数。 |
| [OpenCV](examples/ort_video.py) | 读取 BGR 帧，输出双倍帧率的 AVI 视频。 |
| [PyAV](examples/ort_video.py) | 在相邻时间戳之间插帧，保留可变帧率视频的时序。 |
| [VapourSynth](examples/ort_vapoursynth.vpy) | 在 VSPipe 或 mpv 中倍帧。 |
| [PotPlayer 试播](docs/usage.zh-CN.md#potplayer-独立试播副本) | 将视频拖到对应的启动器切换五种模型，或用 4.25 Lite 试播原生 4K。 |
| [VapourSynth Vulkan](tools/ort_vs_gpu/README.zh-CN.md) | 在 Windows x64 上将 R83 的 GPU 帧交给 CUDA 处理。 |

OpenCV 和 PyAV 示例加上 `--pipelined`，即可在领取上一张插帧前提交下一对源帧。

[接入其他前端](docs/extend-frontend.zh-CN.md) · [视频前端使用指南](docs/usage.zh-CN.md#视频前端)

## 后端

| 后端 | 安装选项 | 运行时选择 |
|:-----|:---------|:-----------|
| CPU | `basic` | `backend="cpu"` |
| CUDA 13 | `cuda13` | `backend="cuda"` |
| TensorRT · CUDA 13 · Windows x64 | `tensorrt-cu13` | `backend="tensorrt"` |
| [MIGraphX](docs/migraphx.zh-CN.md) · Windows x64（实验性） | `migraphx` | `backend="migraphx"` |

[接入其他后端](docs/extend-backend.zh-CN.md) · [异步传输](docs/extend-backend.zh-CN.md#异步提交与异步传输) · [自定义算子](docs/extend-model.zh-CN.md#自定义算子以-tensorrt-的-warpblend-为例)

## 安装

使用 Python 3.11+（VapourSynth 需要 3.12+）。从 [PyPI](https://pypi.org/project/rsb/) 安装 RSB，**用逗号组合前端、后端和模型**。以下命令安装 CPU 后端和默认模型 4.25 Scale8：

```sh
python -m pip install "rsb[basic,model-425s8]"
```

`basic` 提供核心、NumPy 前端和 CPU 推理。已有模型时可以只装 `rsb[basic]`。要使用 OpenCV，可以一起安装：

```sh
python -m pip install "rsb[basic,opencv,model-425s8]"
```

已有 PyAV（`av>=19.1`）时可直接使用 `rsb.pyav`。需要安装 PyAV 时，在同一条命令末尾加上 `"av>=19.1"`。

**从 GitHub 安装**：如果 PyPI 上没有所需的模型或后端，从 [v0.1.0 发布页](https://github.com/Coffecient/RIFE-SuperBoost/releases/tag/v0.1.0)下载对应的 wheel。进入下载目录，在 `pip install` 后加上 `--find-links .`。例如，使用 4.25 Lite：

```sh
python -m pip install --find-links . "rsb[basic,model-425lite]"
```

### NumPy 示例

下面从三帧生成两张中间帧。第二次请求复用 B 的特征。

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

### CUDA 13 和 TensorRT

在 VapourSynth 中使用 CUDA 13 时，可选用 PyPI 上的 ONNX Runtime GPU 1.32.0，其构建支持 CUDA 13：

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 "rsb[vapoursynth,cuda13,model-425s8]" "onnxruntime-gpu==1.32.0"
```

TensorRT 已包含 CUDA 13 支持，**不用另装包**。Windows x64 后端提供 SM 89 算子，运行时按显卡和模型自动选用。TensorRT 要求 ORT GPU **1.26.0**，这个版本在 PyPI 上是 CUDA 12 构建。先下载 [TensorRT 后端 wheel](https://github.com/Coffecient/RIFE-SuperBoost/releases/download/v0.1.0/rsb_tensorrt_cu13-0.1.0-py3-none-win_amd64.whl)，在下载目录执行以下命令，从微软的 CUDA 13 专用源下载 ORT，再将其文件路径直接传给 pip：

```powershell
python -m pip download --no-deps --no-cache-dir --index-url https://pkgs.dev.azure.com/aiinfra/PublicPackages/_packaging/onnxruntime-cuda-13/pypi/simple/ "onnxruntime-gpu==1.26.0"
$tag = python -c "import sys; print('cp%d%d' % sys.version_info[:2])"
$ort = ".\onnxruntime_gpu-1.26.0-$tag-$tag-win_amd64.whl"
python -m pip install --find-links . --extra-index-url https://download.pytorch.org/whl/cu130 --extra-index-url https://pypi.nvidia.com "$ort" "rsb[vapoursynth,tensorrt-cu13,model-425s8]"
$env:NVIDIA_TF32_OVERRIDE = '0'
```

在同一终端运行示例，将 `backend="cpu"` 改为 `backend="cuda"` 或 `backend="tensorrt"`。TensorRT 可加 `cache_dir="./cache"` 复用引擎。VapourSynth Vulkan 帧还需[加载 R83 桥接插件](tools/ort_vs_gpu/README.zh-CN.md#加载插件)。

Windows 上的 [MIGraphX](docs/migraphx.zh-CN.md) 需要 ORT GPU 1.32 或更高版本，与 TensorRT 要求的 1.26.0 不兼容，请分开安装。

## 模型

| 安装选项 | 模型 ID |
|:---------|:--------|
| `model-425s8` | `4.25-scale8`（默认） |
| `model-426s8` | `4.26-scale8` |
| `model-425lite` | `4.25-lite` |
| `model-425` | `4.25` |
| `model-426` | `4.26` |

模型包提供标准 ONNX 图。安装多个模型后，用 `installed_model("4.25-lite")` 切换。Scale8 调整了第一级推理尺度，不改变权重。

[使用指南](docs/usage.zh-CN.md) · [模型扩展](docs/extend-model.zh-CN.md) · [MIT 许可证](LICENSE) · [第三方声明](THIRD_PARTY.md)
