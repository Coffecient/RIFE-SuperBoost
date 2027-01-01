# AMD RDNA 3 · 实验性 MIGraphX

[项目首页](../README.zh-CN.md) · [使用指南](./usage.zh-CN.md) · [选择插件和显卡](#选择插件和显卡) · [780M 实测](#780m-实测)

在 Windows 上用 Radeon 780M 验证了五种模型配置和四种普通内存前端。
准备好[标准 ONNX 双图](./usage.zh-CN.md#选择模型)后，显式选择 `backend="migraphx"`，
省略 TensorRT 的 `acceleration`。默认 `auto` 不探测 AMD。

输入和输出为普通内存中的 RGBH。使用支持插件共享设备分配器的 ORT，编码和合成会话通过
IOBinding 在同一块 GPU 上共享输入和 FP32 特征。命中的端点无需重新上传。
工作线程按序执行上传、推理和回读；此入口不接收 HIP 外部指针、CUDA 帧或 R83 设备帧。

## 选择运行环境

- **Windows**：[适配层](../packages/ort/src/rife_superboost_ort/_runtime/backends/migraphx.py)为 AMDGPU EP 设置 `profile=migraphx`。
  未指定插件且宿主尚未注册时，查找当前用户已安装的 [Windows ML AMD GPU EP](https://learn.microsoft.com/en-us/windows/ai/new-windows-ml/supported-execution-providers#amd-gpu-amd)
  1.8 包族，不下载、不改 PATH。本机验证组合为 780M、ORT 1.32.0、AMD GPU EP 2.2611.67.0。
  也可在独立目录使用 [AMD HIP EP 0.5.7 完整 Windows SDK](https://github.com/ROCm/hip-ep/releases/download/v0.5.7/hipep_0.5.7_windows.zip)
  中的 AMDGPU EP（MIGraphX 2.20.0）。该 ZIP 缺少 `triton_amd_codegen.dll`；从其
  [构建清单](https://github.com/ROCm/hip-ep/blob/v0.5.7/cmake/deps.txt#L42)指定的
  [配套 SDK](https://github.com/ROCm/hip-ep/releases/download/v0.5.5/migraphx-sdk-windows-d0ae9c21.tar.gz)
  提取该文件到同一 `bin`，不要覆盖 WinML 目录。下例假设已将完整 SDK 解压到 `.dep/amd/windows` 并补齐依赖。
- **Linux**：按 AMD 的 [MIGraphX](https://rocm.docs.amd.com/projects/AMDMIGraphX/en/latest/install/install-migraphx.html)
  和 [ORT 插件](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/onnxruntime.html)
  说明安装匹配目标 GPU 的 ROCm、MIGraphX 和 `onnxruntime-ep-migraphx`。
  以 ROCm 10.2 的 pip 路径为例，插件依赖 ORT 1.29.x 和同源的 `migraphx-libs`。
  直接注册独立 MIGraphX EP，不传 Windows 的路由参数。原生 Linux 独显尚待实测。
  本机 WSL2 的 ROCm 能枚举 780M，但 ORT 1.29 未暴露 AMD GPU，不能替代原生 Linux 验收。

## 选择插件和显卡

在 Windows x64 上，从 [PyPI](../README.zh-CN.md#安装) 安装后端和默认模型：

```powershell
python -m pip install "rsb[migraphx,model-425s8]"
```

该选项使用 ORT GPU 1.32 或更高版本，与 TensorRT 所需的 1.26.0 不兼容，请分开安装。
Linux 上按上文安装 AMD 插件及其配套 ORT 后，选择模型即可，例如 `rsb[model-425s8]`。
运行仓库中的示例时，也可以从源码安装运行时：`python -m pip install ./packages/ort`。
下列参数均可省略，仅用于 `migraphx`。NumPy、OpenCV、PyAV 示例和核验工具使用相同的命令行参数。

| Python 参数 | 命令行参数 | 用途 |
|---|---|---|
| `amd_ep_library` | `--amd-ep-library` | 可信 EP 动态库的路径（`str` 或 `Path`），不是 SDK 目录。未指定时优先复用宿主已注册的插件。切换插件请另起进程。 |
| `amd_device_id` | `--amd-device-id` | ORT 报告的 PCI 设备型号 ID，Python 传整数，命令行可写十进制或 `0x` 十六进制。多张卡匹配同一 ID 时会报错，改用序号。 |
| `amd_device_index` | `--amd-device-index` | 当前 EP 枚举到的 AMD GPU 中从 0 开始的序号，不能与 ID 同时指定。枚举顺序可能随环境改变。 |

不指定显卡时优先选明确标记的独显，否则用该 EP 枚举到的第一块 AMD GPU。检查 `rsb.info` 中的
`provider`、`device_name`、`amd_device_id`、`amd_device_index`、`amd_ep_library` 及可用时的 `amd_driver_version`。
两图必须完全分配给该 EP；缺插件、无匹配设备、算子回退或内存绑定失败均报错，不转 CPU。

以下 `0x1900` 是本机 780M 的型号 ID，不是架构名 `gfx1103`，也不是通用的 780M 选卡值。首次运行可省略选卡参数，先看实际设备信息。

```python
from rife_superboost_ort import Interpolator, installed_model

with Interpolator(installed_model(), width=1920, height=1080, backend="migraphx") as rsb:
    print(rsb.info)
```

使用本地导出和独立 SDK 时，可以显式指定模型目录和插件：

```python
from rife_superboost_ort import Interpolator

with Interpolator("build/ort/4.25-scale8", width=1920, height=1080, backend="migraphx",
                  amd_ep_library=".dep/amd/windows/hipep-0.5.7/bin/amdgpu-ep.dll",
                  amd_device_id=0x1900, cache_dir="build/ort/cache-220") as rsb:
    print(rsb.info)
```

```powershell
python examples/ort_numpy.py build/ort/4.25-scale8 --backend migraphx --cache-dir build/ort/cache
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend migraphx --cache-dir build/ort/cache --runs 32
# 指定独立 SDK。两条命令分别演示按型号 ID 和按序号选卡。
$ep = '.dep/amd/windows/hipep-0.5.7/bin/amdgpu-ep.dll'
python examples/ort_numpy.py build/ort/4.25-scale8 --backend migraphx --amd-ep-library $ep --amd-device-id 0x1900 --cache-dir build/ort/cache-220
python tools/check_ort_runtime.py build/ort/4.25-scale8 --backend migraphx --amd-ep-library $ep --amd-device-index 0 --cache-dir build/ort/cache-220 --runs 32
```

## 视频示例

[PyAV](./usage.zh-CN.md#opencv-和-pyav) 和 [VapourSynth](./usage.zh-CN.md#vapoursynth) 复用相同的设备设置。
VSPipe 用 `-a` 传 Python 参数名；可将下面的 `-a amd_device_index=0` 换成 `-a amd_device_id=0x1900`。
建议为插件和缓存传绝对路径，避免脚本工作目录变化。

```powershell
python examples/ort_video.py pyav build/ort/4.25-scale8 input.mp4 doubled-amd.mp4 --backend migraphx --amd-device-index 0 --cache-dir build/ort/cache
vspipe -a backend=migraphx -a "amd_ep_library=$(Resolve-Path .dep/amd/windows/hipep-0.5.7/bin/amdgpu-ep.dll)" -a amd_device_index=0 examples/ort_vapoursynth.vpy --
```

## 编译与缓存

首次输入会触发编译，冷启动可能需要数分钟。建议使用可写、可信的本机缓存目录，按两图、
补边尺寸和运行环境分开存放；不要将编译产物复制到其他目标卡。迁移时复用 ONNX 和测试输入。
同一个 `cache_dir` 可跨驱动更新继续使用。Windows 按匹配显卡的显示驱动版本分区，Linux 按内核及可读的
`amdgpu` 模块版本分区。设备、ORT、插件及其文件信息也参与分区。驱动变化后会重新编译，旧缓存不自动删除。
Windows 无法读取驱动版本时，省略 `cache_dir` 可运行，但不会使用项目的持久缓存。

## 780M 实测

[核验工具](../tools/check_ort_runtime.py)用 CPU 独立重编码，报告三张输出的误差、AMD 节点分配和反序领取结果；连续交付计时不包含冷建。
同时报告插件路径及可识别的 MXR 版本；WinML 包版本或 EP ABI 版本不能代替 MIGraphX 版本。
AMD 的 `reverse_bitwise` 检查领取结果与该次请求的输出是否逐位一致；`repeat_bitwise` 和
`repeat_vs_first` 单独记录重复合成的差异。780M 上部分尺寸即使串行重复也会有 FP16 末位波动。

**780M 接入验证（Windows，驱动 32.0.32031.5009，MIGraphX 2.20.0）。** 五档标准双图均通过
201×99（补至 256×128）核验。每档预热后分别测 8 对单请求和双请求，三张输出对 CPU 的最大 MAE 为
1.01×10⁻⁵。反序领取逐位一致，重复合成不逐位一致，最大绝对差为 0.00048828125。
另用 4.25 Scale8 验证 NumPy、OpenCV、PyAV 和 VapourSynth Host；视频输入 202×100，8 帧输出 16 帧。

**已知性能问题（780M，上述 Windows 插件，MIGraphX 2.18.0）。** 4.25 Scale8 的 1080p 标准图
在预热后仍约 1.25–1.29 秒/生成帧，合成缓存约 2.74 GiB。该版本把 5 处双线性 GridSample 展为
60 次 GatherND，并按通道生成巨型索引。仅改采样表达的诊断图约 0.32 秒/帧，未作为运行选项交付。
**2.20.0 不需要改图。** 同一台 780M 上原始标准图已命中 5 个专用采样内核，合成缓存约 93 MiB。
更新驱动前的 8 对短测约 281–296 ms/生成帧；驱动 32.0.32031.5009 下重编后，新进程预热 16 对再测
32 对为单请求 366、双请求 363 ms/生成帧。两次编译产物和测量条件不同，不能据此单独判断驱动影响。

换插件时优先检查是否命中
[专用采样内核](https://github.com/ROCm/AMDMIGraphX/blob/92f34981c5fdf2bb6ced168404193b216aab8afe/src/targets/gpu/jit/gridsample.cpp#L62)；
可单独设 `MIGRAPHX_TRACE_EVAL=1` 查看指令，正常测速时关闭。仅看 ORT 分区无法区分两种实现。
