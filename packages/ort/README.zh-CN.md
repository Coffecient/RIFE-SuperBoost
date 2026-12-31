# RSB-ORT · NumPy 与视频插帧

所有前端共用一套 ONNX Runtime 插帧接口，通过模型目录选择 RIFE 配置。
输入可以是 NumPy 数组或 CUDA 上的 RGBH 张量。视频适配器支持普通内存，VapourSynth R83 还可选硬件帧。
解码、缩放、色转和播放时序留在视频管线。

## 选择模型

| 模型目录名 | 基础权重 | 五级尺度分母 |
|---|---|---|
| `4.25-scale8`（导出默认） | 4.25 | 8 / 8 / 4 / 2 / 1 |
| `4.26-scale8` | 4.26 | 8 / 8 / 4 / 2 / 1 |
| `4.25-lite` | 4.25 Lite | 32 / 16 / 8 / 4 / 1 |
| `4.25` | 4.25 | 16 / 8 / 4 / 2 / 1 |
| `4.26` | 4.26 | 16 / 8 / 4 / 2 / 1 |

五档均提供标准 ONNX 双图（CPU / CUDA）和可选的六处融合图（TensorRT）。
Scale8 只调整首级尺度，不换权重；Lite 是独立权重，末级从 4 直接到 1。
均采用 Coarse012 混合精度、128 右下补零和运行时标量时间步。原尺度不代表全 FP32。
模型目录不通用：即使尺度或基础权重相同，也不能混用不同 ID 的标准图和融合包。

已有导出时直接选目录，不需要原始权重、导出器或 ONNX 解析器。自行导出时，在
[开发环境](../../tools/requirements-ort.txt)中按[资产清单](../../models/manifest.json)准备
对应的 `assets/upstream/<基础权重 ID>/checkpoint/flownet.pkl`，通过 `--models-dir`
指定包含 `assets` 的目录（默认 `models`）。[导出器](../../tools/optimize/export_ort.py)
核对权重散列、模型结构、精度，并用 CPU 跑两种尺寸和三个时刻。它不会下载权重。

```powershell
$model = '4.25-lite'
python tools/optimize/export_ort.py --model $model --models-dir models
# 输出 build/ort/4.25-lite；--output 指定的是上一级目录。省略 --model 仍导出 4.25-scale8。
```

## 运行示例

在仓库根目录执行。以下以 Lite 为例；在独立的 Python 3.11+ CPU 环境中：

```powershell
python -m pip install "./packages/ort[cpu]"
python examples/ort_numpy.py build/ort/4.25-lite
python -m unittest discover -s packages/ort/tests -v
```

已有 ORT GPU 环境时安装 `./packages/ort`，**不加** `[cpu]`，不要混装两种 ORT wheel。
同一个[示例](../../examples/ort_numpy.py)也能直接使用 CUDA EP，或用可信的 TensorRT 融合包：

```powershell
# 标准图，不需要 TensorRT
$model = '4.25-lite'
python examples/ort_numpy.py "build/ort/$model" --backend cuda
# 已准备好下文的 TensorRT 环境和融合包
$env:NVIDIA_TF32_OVERRIDE = "0"
python examples/ort_numpy.py "build/ort/$model" --backend tensorrt --acceleration "build/ort/trt-fused/$model" --cache-dir build/ort/cache
```

默认用小尺寸移动图案。各路径均可加 `--frames PATH` 读取 `float16[N,3,H,W]`
的 NumPy 文件的前三帧。TensorRT 会按补边尺寸建会话，首次使用新尺寸时可能需要冷建引擎。
同一进程可用同一版插件分别创建多个模型的实例；切换插件二进制版本需要新进程。
旧版平铺的 Scale8 融合目录仍可直接传给 `--acceleration`。

## AMD RDNA 3 · 实验性 MIGraphX

显式选 `backend="migraphx"`，使用**标准双图**，不提供 TensorRT 的 `acceleration`。
使用支持插件共享设备分配器的 ORT（按以下两端匹配版本）。调用方仍用 Host RGBH；同一设备上的两张图通过
IOBinding 共享输入和 FP32 特征，缓存命中的端点不重新上传。按序工作线程负责上传、推理和
回读，不承诺多个请求在 GPU 上并发。暂不提供 HIP 外部指针、CUDA 帧或 R83 设备桥。

- **Windows**：使用已安装的 [Windows ML AMD GPU EP](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers#amd-gpu-amd)，
  显式选择 `profile=migraphx`。本机验证组合为 780M、ORT 1.32.0、AMD GPU EP 2.2611.67.0。
  [适配层](src/rife_superboost_ort/_migraphx.py)只查当前用户的已安装包，不下载、不改 PATH。
  **另有已验证的新版路径**：在独立目录使用 [AMD HIP EP 0.5.7 完整 Windows SDK](https://github.com/ROCm/hip-ep/releases/download/v0.5.7/hipep_0.5.7_windows.zip)
  中的 AMDGPU EP（MIGraphX 2.20.0）。该 ZIP 缺少 `triton_amd_codegen.dll`；从其
  [构建清单](https://github.com/ROCm/hip-ep/blob/v0.5.7/cmake/deps.txt#L42)指定的
  [配套 SDK](https://github.com/ROCm/hip-ep/releases/download/v0.5.5/migraphx-sdk-windows-d0ae9c21.tar.gz)
  提取该文件到同一 `bin`，不要覆盖 WinML 目录。核验工具可用 `--amd-ep-library` 显式选取。
- **Linux**：按 AMD 的 [MIGraphX](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/install/install-migraphx.html)
  和 [ORT 插件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html)
  说明安装匹配目标 GPU 的 ROCm、MIGraphX 和 `onnxruntime-ep-migraphx`。
  以 ROCm 10.2 的 pip 路径为例，插件依赖 ORT 1.29.x 和同源的 `migraphx-libs`。
  直接注册独立 MIGraphX EP，不传 Windows 的路由参数。原生 Linux 独显尚待实测。
  本机 WSL2 的 ROCm 能枚举 780M，但 ORT 1.29 未暴露 AMD GPU，不能替代原生 Linux 验收。

两端都可复用宿主已注册的对应插件。只选该 EP 暴露的 AMD GPU，优先明确标记的独显，
否则用枚举到的第一块；检查 `rsb.info.device_name` 和 `provider`。两图必须完全分配给该 EP；
缺插件、无设备、算子回退或内存绑定失败均报错，不转 CPU。其他设备和驱动组合需独立验收。

```powershell
python examples/ort_numpy.py build/ort/4.25-scale8 --backend migraphx --cache-dir build/ort/cache
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend migraphx --cache-dir build/ort/cache --runs 32
# 在新进程中显式指定完整 AMD SDK；此例假设已解压并补齐上述依赖。
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend migraphx --amd-ep-library build/ort/amd-test/hipep-0.5.7/bin/amdgpu-ep.dll --cache-dir build/ort/cache-220 --runs 32
```

按首次实际输入编译，冷启动可能需要数分钟，不能用建会话耗时代表首帧延迟。建议使用可写、可信的本机缓存目录，按两图、
补边尺寸和运行环境分开存放；不要将编译产物复制到其他目标卡。迁移时复用 ONNX 和测试输入。
核验工具用 CPU 独立重编码，报告三张输出的误差、AMD 节点分配和反序领取结果；连续交付计时不包含冷建。
同时报告插件路径及可识别的 MXR 版本；WinML 包版本或 EP ABI 版本不能代替 MIGraphX 版本。

**已知性能问题（780M，上述 Windows 插件，MIGraphX 2.18.0）。** 4.25 Scale8 的 1080p 标准图
在预热后仍约 1.25–1.29 秒/生成帧，合成缓存约 2.74 GiB。该版本把 5 处双线性 GridSample 展为
60 次 GatherND，并按通道生成巨型索引。仅改采样表达的诊断图约 0.32 秒/帧，未作为运行选项交付。
**2.20.0 不需要改图。** 同一台 780M 上原始标准图已命中 5 个专用采样内核，合成缓存约 93 MiB。
更新驱动前的 8 对短测约 281–296 ms/生成帧；驱动 32.0.32031.5009 下重编后，新进程预热 16 对再测
32 对为单请求 366、双请求 363 ms/生成帧。两次编译产物和测量条件不同，不能据此单独判断驱动影响。
这些是本机数据，不是 RDNA 3 的性能上限。换插件时优先检查是否命中
[专用采样内核](https://github.com/ROCm/AMDMIGraphX/blob/92f34981c5fdf2bb6ced168404193b216aab8afe/src/targets/gpu/jit/gridsample.cpp#L62)；
可单独设 `MIGRAPHX_TRACE_EVAL=1` 查看指令，正常测速时关闭。仅看 ORT 分区无法区分两种实现。

## 视频前端：2 倍帧率

按需安装，已有对应依赖时可直接用。以下假设已经按上文选好 ORT。OpenCV 可选项安装
headless 版本；已有兼容的 `cv2` 时无需另装第二个 wheel。基础入口不导入任何视频前端。

~~~powershell
python -m pip install "./packages/ort[vapoursynth]"  # 已有 VS 的播放器请装到它实际使用的 Python
python -m pip install "./packages/ort[opencv]"       # BGR8，恒定帧率
python -m pip install "./packages/ort[pyav]"         # RGB24，支持可变帧率
~~~

这些模块都提供 `interpolate_2x(rsb, ...)`，复用同一个 [Interpolator](src/rife_superboost_ort/_runtime.py) 接口。
**一个实例同一时间只交给一条管线**，尺寸与输入一致，处理完再关闭。有限片段 A、B、C 输出
A、AB、B、BC、C、C；尾帧分成两个半时长，不虚构下一个邻帧。需要任意插值时刻时使用下文的数组接口。

### VapourSynth：按需拉取

[VSPipe / mpv 示例](../../examples/ort_vapoursynth.vpy)使用普通内存 RGBH。VSPipe 默认运行 8 张色块；
mpv 注入 `video_in` 时示例按限幅 BT.709 YUV 处理，原帧直接交付，仅插帧转回 YUV。其他素材请匹配色彩参数。
VSScript 须使用装有本包和 ORT 的解释器；可用 `python -m vapoursynth check-env` 检查 R83 配置。

~~~powershell
vspipe -r 4 -a trace_path=rsb.jsonl examples/ort_vapoursynth.vpy --
vspipe -r 4 -a "model_dir=$(Resolve-Path build/ort/4.25-lite)" examples/ort_vapoursynth.vpy --
mpv --vf=vapoursynth=file=examples/ort_vapoursynth.vpy:concurrent-frames=4 input.mp4
~~~

自建脚本可直接调用 [适配器](src/rife_superboost_ort/vapoursynth.py)：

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

用[准备工具](../../tools/prepare_ort_potplayer.py)创建副本时，默认从本仓库的
`.dep/tensorrt/cu13/TensorRT-10.16.1.11/bin` 加载 TensorRT。SDK 在其他位置时传
`--sdk <bin 目录>`。已配置外置 SynthFilter 的试播副本沿用保存的 SDK 路径，可用
`python tools/prepare_ort_potplayer.py --model 4.25-lite --launch "影片路径"` 单次选择模型；
不修改试播副本的默认值。准备副本时传 `--model` 则保存该选择并预热两档尺寸。
显式选择使用 `build/ort/<ID>` 和 `build/ort/trt-fused/<ID>`，只走 TensorRT。
不传参数的旧副本继续用原 M5.4 模型与缓存。

### VapourSynth R83：可选的 GPU 帧入口

Windows x64 上先[构建匹配 R83 的原生桥](../../tools/ort_vs_gpu/README.zh-CN.md)。Vulkan 与 CUDA:0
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

[适配器](src/rife_superboost_ort/vapoursynth_gpu.py)要求固定尺寸的 GPU RGBH；也可换成下文的 TensorRT
执行实例。原帧和末帧共享 GPU 平面，插帧经 CUDA 写入新的 VS 帧。模型输入缓存和输出写回有设备内复制，
VS 导出时也可能复制；不是整条管线零拷贝。若缩小推理，先在后处理放回交付尺寸再旁路。
两端本来就是 GPU 节点时省去上传和下载，在同一设备上交错。无需核显或跨卡调度；
外置 SynthFilter 和 mpv 示例继续使用 Host 入口，不自动加载原生桥。

### OpenCV 和 PyAV：顺序迭代

[视频示例](../../examples/ort_video.py)从源文件解码，写入**新文件**，只处理 SDR 视频轨，不复制声音或字幕。
OpenCV 使用 FFV1/AVI，要求偶数宽高；PyAV 使用 libx264rgb 无损 MP4，需要相应编码器。
示例支持与数组入口相同的 `--backend`、`--acceleration`、`--cache-dir`。

~~~powershell
python examples/ort_video.py opencv build/ort/4.25-scale8 input.mp4 doubled.avi --pipelined
python examples/ort_video.py pyav build/ort/4.25-scale8 input.mp4 doubled.mp4 --pipelined
~~~

~~~python
from contextlib import closing
from rife_superboost_ort.opencv import interpolate_2x  # 或从 rife_superboost_ort.pyav 导入

with closing(interpolate_2x(rsb, frames, pipelined=True)) as outputs:
    for image in outputs:
        consume(image)
~~~

- [OpenCV](src/rife_superboost_ort/opencv.py) 收发 `uint8[H,W,3]` BGR，支持带行距的 ROI 和下一次读取即被覆盖的缓冲。
  输出归调用方，可长期持有。帧率由写入方指定；需要原始 PTS 时选 PyAV。
- [PyAV](src/rife_superboost_ort/pyav.py) 接收按显示顺序解码的 `VideoFrame`，返回独立 RGB24 帧。
  同一段必须有固定正时基和严格递增的 PTS。输出时基减半，相邻 a、b 对应 2a、a+b，
  保留非零起点和奇数间隔。末帧时长依次取显式 `last_duration`（输入 tick）、帧的正时长、上一间隔；
  单帧且无时长时需显式给出。不要用平均帧率重建 PTS。
- 默认提交一对即领取；`pipelined=True` 允许先读下一张并提交下一对，可能增加首帧等待。
  跳转、切换片源或中途退出时先关闭迭代器，丢弃尚未领取的请求，再以新迭代器开始，避免复用旧特征。
  输入迭代器和解码器由调用方管理。两个前端[共用提交和色转](src/rife_superboost_ort/_video.py)：
  已装 OpenCV ≥4.13 时使用并行查表，否则用 NumPy。两条路径均按 255 归一化，输出裁到 0–1 后舍入到 8 位。

## 一个请求，或两对同时在途

```python
from rife_superboost_ort import Frame, Interpolator

# a, b, c 是同一片源的三张 NumPy RGBH 帧。换片源时换 source。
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
  `discard()` 一个再提交，不会偷偷丢结果或预测下一对。可反序领取。
  不相邻的两对若需要四个输入，提交可能等待旧输入的最后一次读取，**不用先领取旧结果**。
- `request.pending` 表示仍持有未领取的结果；`request.done()` 表示合成已结束，不表示 Host 数据已回读；
  `result(out=None)` 等到可读，`discard()` 等到可安全复用但不回读。与下面的 `device_result` 三者择一、仅一次。退出上下文或 `close()`
  会等完并放弃所有未领结果。推理异常不换后端重跑；关闭失效实例再重建。

### 谁可以复用内存

| 边界 | 输入 | 输出 |
|---|---|---|
| Host（已实现） | 调用方在提交期间保证源数据稳定；提交返回后即可归还或改写。运行时持有自己的副本和特征，不持有源数组。 | 领取时才向可写、同尺寸同类型的 `out` 复制，或返回新数组。返回时内部输出槽已归还，数组归调用方，持有多久都不会被后续请求覆盖。 |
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
- 借用视图可能带补边行距，不要修改或在退出后再读。异步工作须在块内排到消费流，或在退出前将其他
  使用流的完成依赖接回消费流。进入后请求即不再 pending，未退出的借用仍占一个槽。已归还的槽在满时
  按归还顺序等到可复用；关闭会等完已归还的工作。标准 CUDA EP 会先等有序工作线程发布就绪事件。
- `request.result()` 仍可把设备输入的结果领到 Host。纯设备路径不分配运行时的锁页暂存帧。
  [设备交接核对器](../../tools/check_ort_device.py)覆盖输入立即改写、不同流、反序、慢消费者与混合收发：
  `python tools/check_ort_device.py build/ort/4.25-scale8`。融合路径另传 `--acceleration`、`--cache-dir` 和已有计划对应的 `--frames`。

## 选择执行路径

标准目录来自 [export_ort.py](../../tools/optimize/export_ort.py)，包括同一检查点的编码图、合成图、
`export.json` 和许可证。给出**可信**的 `acceleration` 目录才允许加载 TensorRT 融合插件；
生成方法见 [融合包构建说明](../../tools/triton_warp/README.md#build-the-optional-runtime-bundle)。

| backend | graph_variant（双图） | provider（实际节点归属） | execution（缓冲与提交） |
|---|---|---|---|
| `cpu` | `standard` | CPUExecutionProvider | `cpu` |
| `cuda` | `standard` | CUDAExecutionProvider | `cuda` |
| `migraphx` | `standard` | Windows: AMDGPUExecutionProvider / Linux: MIGraphXExecutionProvider | `migraphx` |
| `tensorrt` | `trt-fused` | TensorrtExecutionProvider | `cuda` |

- 默认 `auto` 保持原行为：无加速目录用 CPU；给出目录时先检查来源、插件、SM、EP 和精度环境。
  可选加速会话初始化失败时改用标准 CPU 图，原因见 `info.fallback_reason`。不会主动尝试 CUDA 或 MIGraphX。
  强制路径缺依赖即报错，不静默切换。损坏的标准图和推理阶段错误不降级。
- 两条 NVIDIA 路径都用 PyTorch 的 CUDA 设备 0、流、事件及锁页缓冲。标准 CUDA 不注册插件，
  不需要 TRT 或引擎缓存。独立 CUDA EP 在 ORT 1.32 禁用同步后曾于会话析构时中止进程，
  因此保留 ORT 默认同步，和 CPU 共用单工作线程实现异步提交；TensorRT 仍直接异步提交到计算流。
  融合包目前适用 Windows、ORT GPU 1.26.0、TensorRT 10.16.1，
  需在启动前设 `NVIDIA_TF32_OVERRIDE=0`，把 TRT 的 bin 加入 PATH，进程首次使用 TRT EP 前
  注册插件，同进程不切换构建。可选缓存由 TRT EP 管理。
- `rsb.info` 提供上表三项、两图目录与 SHA、ORT 版本、补边尺寸、模型精度和执行精度说明。
  Coarse012 是图边界（编码 4 个 FP32，合成 33 个 FP32、22 个 FP16 卷积），不是内部累加位宽。
  CPU 可提升半精度；TRT 说明依据已核验的强类型组合，并非运行时逐层检查。ORT 1.32
  在 TRT 10 上曾建成 55 个 FP32 合成卷积，所以它能用于标准 CUDA，但不自动用于融合包。
- 兼容原预览版：`standard`、`m4` 分别是 `cpu`、`tensorrt` 的别名。仍可读旧版
  `m4-full` 清单和 `info.variant`。新代码按上表查询，不从图名推断设备。

## 维护和回归

- [模型描述](src/rife_superboost_ort/_models.py)集中定义允许的结构、对齐、精度和派生关系。
  只信任已审核的描述，不能靠改导出清单新增型号。导出器和运行时共用描述；
  新模型若改变了图切点，必须重新审核融合派生，不应直接沿用已有插件图。
- [会话选择](src/rife_superboost_ort/_sessions.py)核实实际 EP、选项及分区。
  [请求循环](src/rife_superboost_ort/_runtime.py)不判断图名或 EP，只依赖[有序执行契约](src/rife_superboost_ort/_backend.py)。
  新后端必须保证：第 N 次计算完成时，前 N 次对输入的读取均已结束；即使后端内并行，
  也要先满足此条件才能向调用方报告完成。等待不能销毁尚未领取的结果。
- 单测不要求下载权重。无导出时仍用小型 NumPy 会话跑实际 CPU 工作线程、缓存和收发；
  有标准图时同一组请求另对独立 ORT 结果逐位验证。带模型的集成测试在没有资产时明确跳过。
  在导出环境设置 `RSB_MODELS_DIR` 为上述权重根目录，再运行 `python -m unittest tools.test_export_ort -v`，
  可在临时目录重导全部五档，检查标准图、六处融合的节点参数及流场连接，不需要 TensorRT。
- [回归工具](../../tools/check_ort_runtime.py)不依赖私人实验目录，默认生成小尺寸图案。
  它用独立双会话重编码两端、核对实际调用次数和反序领取。可加 `--frames`、`--runs 96`、
  `--json PATH` 测两种在途深度的普通内存交付；性能比较需保持输入、机器和引擎一致。

```powershell
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend cpu
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend cuda
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend tensorrt --acceleration build/ort/trt-fused/4.25-scale8 --cache-dir build/ort/cache
```

[精度复核](../../tools/check_ort_precision.py)在开发环境另跑：传标准目录检查 CPU 优化图的
FP32 提升（需装 onnx）；加 `--trt-log PATH` 改查一份 TRT 详细冷建日志中合成卷积的 I/O 顺序。
它检查的是所给日志，复测前还需确认日志属于目标计划，不能拿其他引擎的记录替代。
