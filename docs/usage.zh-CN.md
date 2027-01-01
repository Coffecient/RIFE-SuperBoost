# RIFE-SuperBoost 使用指南

[项目首页](../README.zh-CN.md) · [性能实测](./benchmarks.md) · [执行路径](#选择执行路径) · [维护和回归](#维护和回归)

各前端共用 `Interpolator` 管理特征缓存和插帧请求。解码、缩放、色彩转换和播放时序由视频管线处理。

| 输入 | 入口 | 适合的任务 |
|---|---|---|
| NumPy 数组、CUDA 张量 | [数组接口](#数组接口) | 指定插值时刻，或为同一对源帧生成多个中间帧 |
| VapourSynth | [普通内存帧](#vapoursynth) · [R83 GPU 帧](#vapoursynth-r83) | 按需取帧、原帧旁路、接入播放器 |
| OpenCV | [BGR8 帧序列](#opencv-和-pyav) | 处理恒定帧率视频 |
| PyAV | [带时间戳的帧序列](#opencv-和-pyav) | 保留显示顺序和可变帧率 |

## 运行示例

只使用发布包时，请看[安装和最小示例](../README.zh-CN.md#安装)，不需要仓库源码。
安装选项可以组合，例如 `rsb[basic,cuda13,model-425s8,model-425lite]`。
在 Windows x64 和 Linux x86-64 上，`basic` 使用 ORT GPU 发行包内置的 CPU EP，不安装 PyTorch 或 CUDA 运行库。
这样追加 CUDA 后端时仍用同一套 ORT，代价是基础安装的 ORT wheel 较大。
安装 `rsb[tensorrt-cu13,model-425s8]` 后，显式指定 `backend="tensorrt"` 即可自动选用对应的图和算子。
下文的 `--acceleration` 是本地开发时的覆盖选项，不是发布包用户的必填项。
以下命令用于运行仓库中的示例脚本，在仓库根目录执行，使用 Python 3.11+（VapourSynth 需要 3.12+）和 PowerShell。先准备[模型目录](#选择模型)，
再选一种后端。示例使用 `4.25-lite`；换模型时，标准目录和融合目录使用相同的模型 ID。
如果已[安装模型包](#安装模型包)，可将 NumPy 示例里的 `build/ort/4.25-lite` 换成 `--model 4.25-lite`。

### TensorRT

Windows x64 上使用 **CUDA 13 版 ORT GPU 1.26.0、TensorRT 10.16.1** 和支持 CUDA 的 PyTorch。
实测环境为 RTX 4060 Laptop（SM 89）。按[安装指南](../README.zh-CN.md#cuda-13-和-tensorrt)安装
`rsb[tensorrt-cu13,model-425lite]` 后，可直接运行：

```powershell
$env:NVIDIA_TF32_OVERRIDE = "0"
python examples/ort_numpy.py --model 4.25-lite --backend tensorrt --cache-dir build/ort/cache
```

自行开发算子或面向其他 SM 构建时，请按[构建指南](../tools/triton_warp/README.md#build-the-optional-runtime-bundle)
生成融合目录，用 `--acceleration` 覆盖 wheel 中的默认选择。下例使用本地 SDK，按实际路径调整第一行：

```powershell
$sdk = (Resolve-Path '.dep/tensorrt/cu13/TensorRT-10.16.1.11').Path
$env:PATH = "$sdk/bin;$env:PATH"
$env:NVIDIA_TF32_OVERRIDE = "0"
python -m pip install ./packages/ort
python examples/ort_numpy.py build/ort/4.25-lite --backend tensorrt --acceleration build/ort/trt-fused/4.25-lite --cache-dir build/ort/cache
```

TensorRT 按补边后的尺寸构建引擎，`--cache-dir` 让后续运行复用已有引擎。
同一进程可用同一版插件打开不同模型；更换插件版本时启动新进程。
旧版平铺的 Scale8 融合目录仍可传给 `--acceleration`。

### CUDA

已有 CUDA 13 版 ORT GPU 和 CUDA 版 PyTorch 时，直接使用标准 ONNX 模型：

```powershell
python -m pip install ./packages/ort
python examples/ort_numpy.py build/ort/4.25-lite --backend cuda
```

### CPU

以下是从源码单独安装 CPU 核心的命令。使用发行包时，选择 `rsb[basic]` 即可。

```powershell
python -m pip install "./packages/ort[cpu]"
python examples/ort_numpy.py build/ort/4.25-lite --backend cpu
```

### 查看结果

[NumPy 示例](../examples/ort_numpy.py)默认生成三张移动图案，也可加 `--frames PATH`
读取 `float16[N,3,H,W]` 的 `.npy` 文件的前三帧。输出依次为 AB 的 25%、75% 时刻和 BC 的中点。
检查 `rsb.info.provider` 确认实际后端；`rsb.stats` 应显示 3 次编码、3 次合成。

AMD RDNA 3 的实验入口使用标准双图和普通内存帧，见 [MIGraphX 配置与实测](./migraphx.zh-CN.md)。

## 选择模型

Python 包与模型分开安装。标准模型目录包含 `encoder.onnx`、`synthesis.onnx`、`export.json` 和许可证。
可以直接用本地目录，也可以安装对应的模型 wheel。模型包不依赖具体后端，不包含 TensorRT 插件或引擎。

| 模型目录名 | 基础权重 | 五级尺度分母 |
|---|---|---|
| `4.25-scale8`（导出默认） | 4.25 | 8 / 8 / 4 / 2 / 1 |
| `4.26-scale8` | 4.26 | 8 / 8 / 4 / 2 / 1 |
| `4.25-lite` | 4.25 Lite | 32 / 16 / 8 / 4 / 1 |
| `4.25` | 4.25 | 16 / 8 / 4 / 2 / 1 |
| `4.26` | 4.26 | 16 / 8 / 4 / 2 / 1 |

五档都可导出标准 ONNX 双图，并从中生成 TensorRT 六处融合图。
Scale8 只调整首级尺度，不换权重；Lite 是独立权重，末级从 4 直接到 1。
五档均使用 Coarse012 混合精度。运行时在右侧和底部补零至 128 的倍数，插值时刻用标量指定。
标准图与融合包按模型 ID 配对。

### 安装模型包

从本地 wheel 安装后，NumPy 示例用 `--model` 选择模型，省略时默认使用 `4.25-scale8`。
不需要下载原始权重或安装导出工具。以 CPU 和 Lite 为例，将 [v0.1.0 发布页](https://github.com/Coffecient/RIFE-SuperBoost/releases/tag/v0.1.0)的 Lite wheel 下载到 `dist/0.1.0`，或将下方路径改为实际下载目录：

```powershell
python -m pip install --find-links ./dist/0.1.0 "rsb[basic,opencv,model-425lite]"
python examples/ort_numpy.py --model 4.25-lite --backend cpu
```

在自己的代码中用 `from rsb import installed_model` 导入模型目录查询函数。
把 `installed_model("4.25-lite")` 返回的路径传给 `Interpolator`，也可以用它替换下文命令里的标准模型目录：

```powershell
$modelDir = python -c "from rsb import installed_model; print(installed_model('4.25-lite'))"
python examples/ort_video.py opencv $modelDir input.mp4 doubled.avi --pipelined
```

### 自行导出和打包

已有导出时直接选目录，无需原始权重、导出器或 ONNX 解析器。自行导出时，在独立的
[开发环境](../tools/requirements-ort.txt)中按[资产清单](../models/manifest.json)准备
对应的 `assets/upstream/<基础权重 ID>/checkpoint/flownet.pkl`，通过 `--models-dir`
指定包含 `assets` 的目录（默认 `models`）。[导出器](../tools/optimize/export_ort.py)
核对权重散列、模型结构、精度，并用 CPU 跑两种尺寸和三个时刻。

```powershell
$model = '4.25-lite'
python tools/optimize/export_ort.py --model $model --models-dir models
# 输出 build/ort/4.25-lite；--output 指定的是上一级目录。省略 --model 仍导出 4.25-scale8。
```

在导出环境中安装 `setuptools>=78`，用[打包脚本](../tools/build_model_wheels.py)生成可选模型包。
脚本检查模型 ID、图的散列和标准双图契约，将 Practical-RIFE 许可证随模型打包。
省略 `--model` 会打包全部五个模型，也可重复指定该参数。输出默认在 `dist/`。

```powershell
python tools/build_model_wheels.py --model 4.25-lite
```

### 构建发行包

根目录的 [pyproject.toml](../pyproject.toml) 声明 `rsb` 和 extras。[核心](../packages/ort/pyproject.toml)、[模型](../packages/models/4.25-scale8/pyproject.toml)和 [TensorRT 后端](../packages/tensorrt-cu13/pyproject.toml)分别维护自己的发行配置。
0.1.1 只更新核心和 `rsb`。在仓库根目录执行：

```powershell
python -m build --wheel --outdir dist/0.1.1 packages/ort
python -m build --wheel --outdir dist/0.1.1 .
```

五个模型和 TensorRT 后端仍使用 0.1.0。需要重新构建这些包时，先准备好五个标准模型和[对应的 TensorRT 导出](../tools/triton_warp/README.md#build-the-optional-runtime-bundle)：

```powershell
python tools/build_model_wheels.py --output dist/0.1.0
python tools/build_model_wheels.py --tensorrt build/ort/trt-fused --output dist/0.1.0
```

后端构建会校验每个融合图的来源，每种 SM 只打包一次插件。当前构建只有 SM 89。发布时先提供核心、模型和后端 wheel，再提供 `rsb`。
TensorRT 用户应从微软的 CUDA 13 专用源下载匹配 Python 版本的 ORT GPU 1.26.0 wheel，并在安装命令中显式传入该文件。
项目的 `[tool.uv.sources]` 配置用于源码开发；pip 不会读取它来选择第三方索引。

## 数组接口

调用 `interpolate` 直接取一张插帧。已知下一对输入时，用 `submit` 先提交两次，再领取结果。
下面用三个普通内存中的 RGBH 数组 `a, b, c` 演示 [TensorRT](#tensorrt) 的特征复用。
使用标准图时，将 `options` 改为 `{"backend": "cuda"}` 或 `{"backend": "cpu"}`。

```python
from rife_superboost_ort import Frame, Interpolator

model_dir = "build/ort/4.25-lite"
options = dict(backend="tensorrt", acceleration="build/ort/trt-fused/4.25-lite",
               cache_dir="build/ort/cache")
source = "clip-1"  # 换片源时换标识
A, B, C = [Frame((source, i), pixels) for i, pixels in enumerate((a, b, c))]
with Interpolator(model_dir, width=a.shape[2], height=a.shape[1], **options) as rsb:
    early = rsb.interpolate(A, B, 0.25)  # 不等 C；编码 A 和 B
    late = rsb.submit(A, B, 0.75)        # 复用两个端点，仅合成
    mid = rsb.submit(B, C, 0.5)          # 复用 B，仅编码 C
    results = early, late.result(), mid.result()
    assert (rsb.stats.encodes, rsb.stats.syntheses) == (3, 3)
    print(rsb.info)
```

### 帧和请求的约定

- 一个实例固定可见宽、高。Host 输入和可选的 `out` 可以是 `float16[3,H,W]` 或独立 R/G/B 三个
  `float16[H,W]` 数组组成的元组。平面可有不同的行距，输出需可写且互不重叠。通常 0–1，不裁值。
  右侧和底部由运行时补零到 128 的倍数，输出只返回可见区域。
- `Frame(key, pixels)` 的 key 必须可哈希、稳定且唯一标识**这份内容**。同一个 key
  在缓存内命中时不再读像素；不要以可复用指针当 key。重新解码、切片源、改色转参数时，
  按需在 key 中加入片源或修订号。跳转、反向、相同端点均可；不要求连续帧号。
- `t` 是从左向右的插值时刻，转换成 FP32 后须在 (0, 1) 内。原帧由前端直接交付。
  同一帧对可以有多个在途时刻；每次请求单独合成，不按右端帧覆盖结果。
- `interpolate(left, right, t, out=None)` 等价于 `submit(left, right, t).result(out)`。
  一个线程驱动一个实例，最多两张未领结果。满时 `submit` 抛 `BufferError`，先领取或
  `discard()` 一个再提交，运行时仅计算已提交的请求。可反序领取。
  不相邻的两对若需要四个输入，提交可能等待旧输入的最后一次读取，**不用先领取旧结果**。
- `request.pending` 表示仍持有未领取的结果；`request.done()` 表示合成已结束，不表示 Host 数据已回读；
  `result(out=None)` 等到可读，`discard()` 等到可安全复用但不回读。与下面的 `device_result` 三者择一、仅一次。退出上下文或 `close()`
  会等完并放弃所有未领结果。推理异常不换后端重跑；关闭失效实例再重建。

### 谁可以复用内存

| 边界 | 输入 | 输出 |
|---|---|---|
| Host | 调用方在提交期间保证源数据稳定；提交返回后即可归还或改写。运行时持有自己的副本和特征，不持有源数组。 | 领取时才向可写、同尺寸同类型的 `out` 复制，或返回新数组。返回时内部输出槽已归还，数组归调用方，持有多久都不会被后续请求覆盖。 |
| CUDA 设备 | `CudaPixels(data, stream)` 标明生产流。缺失端点在等待该流就绪后复制到自有槽，复制结束事件接回生产流。提交返回后允许**在该流上**排队改写。 | `with request.device_result(stream) as rgb:` 借出可见区，只读。进入时消费流等待合成，退出时记录最后使用事件。即使已退出，内部也等消费完成才覆盖。 |

~~~python
import torch
from rife_superboost_ort import CudaPixels, Frame

# a、b 是已在 producer 上生产的 CUDA:0 float16[3,H,W] 张量。
consumer = torch.cuda.Stream(device=0)
req = rsb.submit(Frame(("clip", 0), CudaPixels(a, producer)),
                 Frame(("clip", 1), CudaPixels(b, producer)))
with req.device_result(consumer) as rgb:  # 块内的当前 CUDA 流就是 consumer
    owned = rgb.clone()                  # 需在块外继续用时才复制；也可直接在块内消费
torch.cuda.current_stream(0).wait_stream(consumer)
~~~

- 设备收发要求实际执行为 CUDA，包括融合图。输入也可为三个独立平面的元组；像素须紧排、行距可不同。
  Host 和设备端点可混用。显式传入的流与所有张量都在 CUDA:0。普通 PyTorch 分配会记录上传流；
  外部显存所有者须保留到生产流越过回接的事件。**其他流**要先等待生产流才能改写或归还。
- 借用视图可能带补边行距，退出时会失效。不要修改视图，需在块外使用时请在块内复制。异步工作须在块内排到消费流，或在退出前将其他
  使用流的完成依赖接回消费流。进入后请求即不再 pending，未退出的借用仍占一个槽。已归还的槽在满时
  按归还顺序等到可复用；关闭会等完已归还的工作。标准 CUDA EP 会先等有序工作线程发布就绪事件。
- `request.result()` 仍可把设备输入的结果领到 Host。纯设备路径不分配运行时的锁页暂存帧。
  [设备交接核对器](../tools/check_ort_device.py)覆盖输入立即改写、不同流、反序、慢消费者与混合收发：
  `python tools/check_ort_device.py build/ort/4.25-scale8`。融合路径另传 `--acceleration`、`--cache-dir` 和已有计划对应的 `--frames`。

## 视频前端

选好 ORT 后，按需安装视频依赖。已有对应依赖时可直接用。OpenCV 可选项安装
headless 版本；已有兼容的 `cv2` 时无需另装第二个 wheel。基础入口不导入任何视频前端。

~~~powershell
python -m pip install "./packages/ort[vapoursynth]"  # 已有 VS 的播放器请装到它实际使用的 Python
python -m pip install "./packages/ort[opencv]"       # BGR8，恒定帧率
python -m pip install "av>=19.1"                     # 仅在需要 PyAV 且尚未安装时执行
~~~

这些模块都提供 `interpolate_2x(rsb, ...)`，复用同一个 [Interpolator](../packages/ort/src/rife_superboost_ort/_runtime/interpolator.py) 接口。
**一个实例同一时间只交给一条管线**，尺寸与输入一致，处理完再关闭。有限片段 A、B、C 输出
A、AB、B、BC、C、C；尾帧分成两个半时长，不虚构下一个邻帧。需要任意插值时刻时使用[数组接口](#数组接口)。

### VapourSynth

[VSPipe / mpv 示例](../examples/ort_vapoursynth.vpy)使用普通内存 RGBH。VSPipe 默认运行 8 张色块；
mpv 注入 `video_in` 时示例按限幅 BT.709 YUV 处理，原帧直接交付，仅插帧转回 YUV。其他素材请匹配色彩参数。
VSScript 须使用装有本包和 ORT 的解释器；可用 `python -m vapoursynth check-env` 检查 R83 配置。

脚本默认使用 CPU 和 `4.25-scale8`。VSPipe 用 `-a` 传 Python 参数名，建议为模型、插件和缓存传绝对路径。
下例先用 [TensorRT 后端](#tensorrt)运行已安装的 Lite 模型，再换成 CPU。使用本地导出时，
将 `$modelDir` 改为标准图目录，并为 TensorRT 命令补上 `-a "acceleration=融合目录绝对路径"`。

~~~powershell
$modelDir = python -c "from rsb import installed_model; print(installed_model('4.25-lite'))"
vspipe -r 4 -a backend=tensorrt -a "model_dir=$modelDir" examples/ort_vapoursynth.vpy --
vspipe -r 4 -a "model_dir=$modelDir" -a trace_path=rsb.jsonl examples/ort_vapoursynth.vpy --
~~~

以下 mpv 示例使用脚本默认的本地模型目录 `build/ort/4.25-scale8`：

~~~powershell
mpv --vf=vapoursynth=file=examples/ort_vapoursynth.vpy:concurrent-frames=4 input.mp4
~~~

自建脚本可直接调用[普通内存适配器](../packages/ort/src/rife_superboost_ort/_video/vapoursynth.py)，
沿用[数组示例](#数组接口)的 `model_dir` 和 `options`，无需 GPU 帧桥：

~~~python
from rife_superboost_ort import Interpolator
from rife_superboost_ort.vapoursynth import interpolate_2x

# rgb 是固定尺寸的 Host RGBH VideoNode。建图时不能用 with 提前关闭 rsb。
rsb = Interpolator(model_dir, width=rgb.width, height=rgb.height, **options)
out = interpolate_2x(rsb, rgb, source="clip-1")
out.set_output()
~~~

原帧直通，中间帧只按实际回调提交。VS 可以合并重复取帧、乱序进入、切换工作线程。
同一张图内的中间帧串行使用实例；上游内容换代且帧号会复用时要重新建图。每张图有独立的缓存身份，
`source` 只作日志标签。可传线程安全的 `trace(event)` 观察实际回调的帧对、并发、线程、进入、
提交返回、领取及返回前的单调时钟纳秒数。它不是播放器请求总数，默认不开启。
mpv 流式输入没有可靠的最终帧号，EOF 时宿主可能直接终止右邻请求，不保证补出最后半帧。

**原帧旁路。** 若交付与源图尺寸、格式和色彩语义相同，可在逐帧后处理之后调用
`interleave_originals(src, processed_2x)`。例如：

~~~python
from rife_superboost_ort.vapoursynth import interleave_originals

# src 是与 rgb 对应的限幅 BT.709 YUV。out 为上面的 2× RGBH 图。
processed = out.resize.Bilinear(format=src.format.id, matrix_s="709", range_s="limited")
interleave_originals(src, processed).set_output()
~~~

两个节点必须在同一内存域，时序对应。VS 按需只拉取处理图的真实中间帧，偶数帧和有限片段的
最后一张由源图提供，保留源像素和属性、时长减半；这时 RGBH 适配器的 trace 不再看到偶数帧。
若原图也需要裁剪、调色或缩放，先准备符合交付要求的原帧支路，或直接交付完整处理图。
不要把依赖相邻帧的时域滤镜当作逐帧后处理：它仍可能请求偶数帧。

### PotPlayer 独立试播副本

**已有试播副本时**，在资源管理器打开 `build/ort/potplayer`，把本地视频拖到下表对应的启动器，
或双击启动器再打开视频。每次启动都会开一个新窗口；对比模型时先关掉上一个试播窗口，避免争用显存。
不要直接打开副本里的播放器 EXE。原来的 `Start-ORT.cmd` 仍用保存的默认模型。

| 启动器 | 模型 | 3840×2160 输入的插帧尺寸 |
|---|---|---|
| `Start-4.25-scale8.cmd` | 4.25 Scale8 | 2560×1440 |
| `Start-4.26-scale8.cmd` | 4.26 Scale8 | 2560×1440 |
| `Start-4.25.cmd` | 4.25 原尺度 | 2560×1440 |
| `Start-4.26.cmd` | 4.26 原尺度 | 2560×1440 |
| `Start-4.25-lite.cmd` | 4.25 Lite | 2560×1440 |
| `Start-4.25-lite-4K.cmd` | 4.25 Lite，原生 4K 试播 | 3840×2160 |

普通入口只对高度超过 1440 的片源等比缩小。原生 4K 入口对不超过 4096×2160 的片源保留原尺寸，
更大时仍沿用普通规则。UHD 推理仅在底部补 16 行，输出裁回 3840×2160。建议先用 24 fps SDR 片源对比
两个 Lite 入口。**24→48 是标称输出帧率**，按 Tab 查看实际播放帧率、丢帧和音画同步。
试播会使用副本已有的渲染设置，播放器可能触发显示器的 HDR 模式切换。

在 `build/ort/potplayer/logs/ort.jsonl` 中按同一 `source` 查看 `session` 的宽高、
`ready` 的 `model_id`、`provider` 和 `fps`，以及 `first_midpoint`。仅有 `probe` 表示还在协商格式。
首次遇到新的模型或补边尺寸时，TensorRT 需要构建引擎，之后会复用缓存。

**准备或更新入口**：在仓库根目录使用项目的 Python 环境。已准备过的副本只需执行第一条，
它只刷新启动器，不启动播放器、不改默认模型。后两条是命令行单次试播示例：

```powershell
& .\.venv\Scripts\python.exe -E -B tools/prepare_ort_potplayer.py --launchers-only
& .\.venv\Scripts\python.exe -E -B tools/prepare_ort_potplayer.py --model 4.26 --launch "D:\影片.mp4"
& .\.venv\Scripts\python.exe -E -B tools/prepare_ort_potplayer.py --native-4k --launch "D:\影片.mp4"
```

首次创建副本时，需要 Windows x64 的 PotPlayer、已启用的外置 SynthFilter、项目虚拟环境中的 VapourSynth R83、
CUDA 版 PyTorch、`build/ort/m27a/site` 中的 ORT GPU 1.26.0，以及对应的标准图和融合包
（`build/ort/<ID>` 和 `build/ort/trt-fused/<ID>`）。运行
[`prepare_ort_potplayer.py`](../tools/prepare_ort_potplayer.py) 时省略 `--launchers-only` 和 `--launch`，
可用 `--model` 指定保存的默认模型。工具预热该模型的 1080p 和 1440p 引擎，沿用已有副本设置。
SDK 不在默认目录时传 `--sdk <bin 目录>`，播放器和配置文件不在默认位置时传 `--player-dir` 和 `--profile`。

### VapourSynth R83

Windows x64 上先[下载或构建匹配 R83 的原生桥](../tools/ort_vs_gpu/README.zh-CN.md#加载插件)。Vulkan 与 CUDA:0
必须指向同一块支持外部内存和时间线信号量的显卡；多显卡时可在首次使用 Vulkan 前通过
`vs.core.set_vulkan_device(index)` 选择，建图会核对 UUID。这里以限幅 BT.709、左置色度的 YUV420 为例：

~~~python
import vapoursynth as vs
from rife_superboost_ort import Interpolator
from rife_superboost_ort.vapoursynth import interleave_originals
from rife_superboost_ort.vapoursynth_gpu import interpolate_2x

vs.core.std.LoadPlugin(path="build/ort/m7-vs/rsb_vs_gpu.dll")
gpu = src.std.GPUUpload()  # 此例输入、交付均为 Host YUV
rgb = gpu.resize.Bilinear(format=vs.RGBH, matrix_in_s="709", range_in_s="limited",
                          chromaloc_in_s="left")
rsb = Interpolator(model_dir, width=rgb.width, height=rgb.height, backend="cuda")
mid = interpolate_2x(rsb, rgb)
out = mid.resize.Bilinear(format=src.format.id, matrix_s="709", range_s="limited",
                          chromaloc_s="left", dither_type="none")
interleave_originals(src, out.std.GPUDownload()).set_output()  # 仅下载中间帧
~~~

[适配器](../packages/ort/src/rife_superboost_ort/_video/vapoursynth_gpu.py)要求固定尺寸的 GPU RGBH；也可换成 [TensorRT](#tensorrt)
执行实例。原帧和末帧共享 GPU 平面，插帧经 CUDA 写入新的 VS 帧。模型输入缓存和输出写回有设备内复制，
VS 导出时也可能复制。若缩小推理，先在后处理放回交付尺寸再旁路。
两端本来就是 GPU 节点时省去上传和下载，在同一设备上交错。无需核显或跨卡调度；
外置 SynthFilter 和 mpv 示例继续使用 Host 入口，不自动加载原生桥。

### OpenCV 和 PyAV

[视频示例](../examples/ort_video.py)从源文件解码，写入**新文件**，只处理 SDR 视频轨，不复制声音或字幕。
OpenCV 使用 FFV1/AVI，要求偶数宽高；PyAV 使用 libx264rgb 无损 MP4，需要相应编码器。
下面分别演示默认 CPU 和 TensorRT。视频示例支持与数组入口相同的 `--backend`、`--acceleration`、`--cache-dir` 及 [AMD 插件和选卡参数](./migraphx.zh-CN.md#选择插件和显卡)。

~~~powershell
python examples/ort_video.py opencv build/ort/4.25-lite input.mp4 doubled.avi --pipelined
python examples/ort_video.py pyav build/ort/4.25-lite input.mp4 doubled.mp4 --pipelined `
  --backend tensorrt --acceleration build/ort/trt-fused/4.25-lite --cache-dir build/ort/cache
~~~

~~~python
from contextlib import closing
from rife_superboost_ort.opencv import interpolate_2x  # 或从 rife_superboost_ort.pyav 导入

with closing(interpolate_2x(rsb, frames, pipelined=True)) as outputs:
    for image in outputs:
        consume(image)
~~~

- [OpenCV](../packages/ort/src/rife_superboost_ort/_video/opencv.py) 收发 `uint8[H,W,3]` BGR，支持带行距的 ROI 和下一次读取即被覆盖的缓冲。
  输出归调用方，可长期持有。帧率由写入方指定；需要原始 PTS 时选 PyAV。
- [PyAV](../packages/ort/src/rife_superboost_ort/_video/pyav.py) 接收按显示顺序解码的 `VideoFrame`，返回独立 RGB24 帧。
  同一段必须有固定正时基和严格递增的 PTS。输出时基减半，相邻 a、b 对应 2a、a+b，
  保留非零起点和奇数间隔。末帧时长依次取显式 `last_duration`（输入 tick）、帧的正时长、上一间隔；
  单帧且无时长时需显式给出。不要用平均帧率重建 PTS。
- 默认提交一对即领取；`pipelined=True` 允许先读下一张并提交下一对，可能增加首帧等待。
  跳转、切换片源或中途退出时先关闭迭代器，丢弃尚未领取的请求，再以新迭代器开始，避免复用旧特征。
  输入迭代器和解码器由调用方管理。两个前端[共用提交和色转](../packages/ort/src/rife_superboost_ort/_video/stream.py)：
  已装 OpenCV ≥4.13 时使用并行查表，否则用 NumPy。两条路径均按 255 归一化，输出裁到 0–1 后舍入到 8 位。

## 选择执行路径

在 `rsb.info` 中查看模型图、实际执行提供程序（EP）和缓冲区所在设备：

| backend | graph_variant（双图） | provider（实际节点归属） | execution（缓冲与提交） |
|---|---|---|---|
| `tensorrt` | `trt-fused` | TensorrtExecutionProvider | `cuda` |
| `cuda` | `standard` | CUDAExecutionProvider | `cuda` |
| `cpu` | `standard` | CPUExecutionProvider | `cpu` |
| [`migraphx`（实验性）](./migraphx.zh-CN.md) | `standard` | Windows: AMDGPUExecutionProvider / Linux: MIGraphXExecutionProvider | `migraphx` |

- 默认 `auto`：无加速目录用 CPU；给出目录时先检查来源、插件、SM、EP 和精度环境。
  可选加速会话初始化失败时改用标准 CPU 图，原因见 `info.fallback_reason`。不会主动尝试 CUDA 或 MIGraphX。
  强制路径缺依赖即报错，不静默切换。损坏的标准图和推理阶段错误不降级。
- 两条 NVIDIA 路径都用 PyTorch 的 CUDA 设备 0、流、事件及锁页缓冲。标准 CUDA 不注册插件，
  不需要 TRT 或引擎缓存。独立 CUDA EP 在 ORT 1.32 禁用同步后曾于会话析构时中止进程，
  因此保留 ORT 默认同步，和 CPU 共用单工作线程实现异步提交；TensorRT 仍直接异步提交到计算流。
  运行时在进程首次使用 TRT EP 前注册插件；TRT EP 管理引擎缓存。
- `rsb.info` 提供上表三项、两图目录与 SHA、ORT 版本、补边尺寸、模型精度和执行精度说明。
  Coarse012 是图边界（编码 4 个 FP32，合成 33 个 FP32、22 个 FP16 卷积），不是内部累加位宽。
  CPU 可提升半精度；TRT 说明依据已核验的强类型组合，并非运行时逐层检查。ORT 1.32
  在 TRT 10 上曾建成 55 个 FP32 合成卷积，所以它能用于标准 CUDA，但不自动用于融合包。
- 兼容原预览版：`standard`、`m4` 分别是 `cpu`、`tensorrt` 的别名。仍可读旧版
  `m4-full` 清单和 `info.variant`。新代码按上表查询，不从图名推断设备。

## 维护和回归

包根目录保留公开入口。推理逻辑在[运行时](../packages/ort/src/rife_superboost_ort/_runtime/)，设备执行和 EP 适配在[后端](../packages/ort/src/rife_superboost_ort/_runtime/backends/)，视频读写与色彩转换在[视频适配器](../packages/ort/src/rife_superboost_ort/_video/)。
仓库的 [native](../native/) 放 C++ 源码，[tools](../tools/) 保留构建、导出和核验脚本。

- [模型描述](../packages/ort/src/rife_superboost_ort/_runtime/models.py)集中定义允许的结构、对齐、精度和派生关系。
  只信任已审核的描述，不能靠改导出清单新增型号。导出器和运行时共用描述；
  新模型若改变了图切点，必须重新审核融合派生，不应直接沿用已有插件图。
- [会话选择](../packages/ort/src/rife_superboost_ort/_runtime/sessions.py)核实实际 EP、选项及分区。
  [请求循环](../packages/ort/src/rife_superboost_ort/_runtime/interpolator.py)不判断图名或 EP，只依赖[有序执行契约](../packages/ort/src/rife_superboost_ort/_runtime/backends/base.py)。
  新后端必须保证：第 N 次计算完成时，前 N 次对输入的读取均已结束；即使后端内并行，
  也要先满足此条件才能向调用方报告完成。等待不能销毁尚未领取的结果。
- 在 CPU 环境中执行 `python -m unittest discover -s packages/ort/tests -v`，无需下载权重。无导出时仍用小型 NumPy 会话跑实际 CPU 工作线程、缓存和收发；
  有标准图时同一组请求另对独立 ORT 结果逐位验证。带模型的集成测试在没有资产时明确跳过。
  在导出环境设置 `RSB_MODELS_DIR` 为上述权重根目录，再运行 `python -m unittest tools.test_export_ort -v`，
  可在临时目录重导全部五档，检查标准图、六处融合的节点参数及流场连接，不需要 TensorRT。
- [回归工具](../tools/check_ort_runtime.py)默认生成小尺寸图案。
  它用独立双会话重编码两端、核对实际调用次数和反序领取。可加 `--frames`、`--runs 96`、
  `--json PATH` 测两种在途深度的普通内存交付；性能比较需保持输入、机器和引擎一致。

```powershell
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend cpu
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend cuda
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend tensorrt --acceleration build/ort/trt-fused/4.25-scale8 --cache-dir build/ort/cache
```

[精度复核](../tools/check_ort_precision.py)在开发环境另跑：传标准目录检查 CPU 优化图的
FP32 提升（需装 onnx）；加 `--trt-log PATH` 改查一份 TRT 详细冷建日志中合成卷积的 I/O 顺序。
检查前请核对日志与待测引擎是否匹配。
