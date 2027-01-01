# R83 GPU 帧桥（Windows x64）

[原生滤镜](../../native/ort_vs_gpu/bridge.cpp)把 VapourSynth R83 的 GPU RGBH 帧交给 [Python 适配器](../../packages/ort/src/rife_superboost_ort/_video/vapoursynth_gpu.py)。
[互操作层](../../native/ort_vs_gpu/interop.h)只使用 CUDA Driver API 和核心提供的 Vulkan API；不链接 Python、PyTorch、ORT、TensorRT 或 Vulkan 加载器。
固定尺寸，输出 2N 帧。输入为 0/0 帧率时保留 0/0，帧上已有的有效时长减半。
这是可选构建，不会替换 Host 入口或安装系统插件。

## 构建

需要 MSVC x64、CUDA Toolkit、Vulkan 1.4 头文件、**与运行时一致的 R83 头文件**。
R83 的 Vulkan 函数表与核心版本绑定，不要用新版头编译后拿旧核心加载。
默认读取仓库虚拟环境中的 VS 头文件、CUDA_PATH 和 VULKAN_SDK。以下均从仓库根目录执行：

~~~powershell
& ./tools/ort_vs_gpu/build.ps1
~~~

没有 Vulkan SDK 时只需 Khronos 头文件。下面是本机使用的版本；也可以传自己的头文件路径。

~~~powershell
$dir = (New-Item -ItemType Directory -Force build/ort/m7-vs).FullName
$zip = Join-Path $dir 'Vulkan-Headers-1.4.321.zip'
curl.exe -fsSL -o $zip https://codeload.github.com/KhronosGroup/Vulkan-Headers/zip/refs/tags/v1.4.321
if ((Get-FileHash $zip).Hash -ne 'CACE1D5832FC00287C9B10B27577C41033B2C86434E884EEF5C8DCEA098D5118') { throw 'Unexpected archive' }
Expand-Archive -LiteralPath $zip -DestinationPath $dir
& ./tools/ort_vs_gpu/build.ps1 -VulkanInclude "$dir/Vulkan-Headers-1.4.321/include"
~~~

## 加载插件

使用 RSB 0.1.0 时，先按[安装指南](../../README.zh-CN.md#cuda-13-和-tensorrt)安装 VapourSynth 和 CUDA 13 或 TensorRT 后端。R83 桥接 DLL 不在 PyPI 包中。可直接[下载 Windows x64 插件](https://github.com/Coffecient/RIFE-SuperBoost/releases/download/v0.1.0/rsb_vs_gpu-R83-win_x64.dll)，或按上面的步骤构建。
在脚本中传入 DLL 的绝对路径。自行构建时，改用生成的 `rsb_vs_gpu.dll`。

~~~python
import vapoursynth as vs
from rsb.vapoursynth_gpu import interpolate_2x

vs.core.std.LoadPlugin(path=r"D:\Downloads\rsb_vs_gpu-R83-win_x64.dll")
# gpu 是固定尺寸 GPU RGBH，rsb 是同尺寸 CUDA 或 TensorRT 执行实例。
output = interpolate_2x(rsb, gpu)
~~~

保留实例直到图上所有请求完成。使用前检查 Vulkan 与 CUDA:0 指向同一设备，必要时在创建 GPU 节点前调用
`vs.core.set_vulkan_device(index)`。原生建图按 UUID 核实，设备不匹配或无法导出内存/时间线会失败。
Python 入口拒绝 Host 帧。若绕过适配器直接向原生的 `vnode:gpu` 参数传 Host 节点，
R83 可能自动插入上传节点。测量时显式指定上传和下载，检查各段的 `gpu_resident`。

## 交接边界

- 原帧和末帧保持用普通取帧，共享只读平面；只为真正的中间帧取得两个可导出输入和一个新建输出。
  上游可并发备帧，单个实例由 `fmParallelRequests` 串行处理就绪回调。
- 原生使用 VSFunction 持有回调，按命名参数 `callback(n, stream, left, right, out)` 调用。
  `n` 是左端源帧号，`stream` 是非默认 CUDA 流；每帧按 R、G、B 顺序各传一对设备地址和**字节**行距。
  输入只读。不得保存指针供后续请求使用，或在回调外继续向该流追加本帧工作。
- CUDA 以整块导入、按偏移访问；Windows 每次导出拿到的 NT 句柄由桥关闭。按 `memoryId` 缓存至多 12 个映射，
  单次 9 个平面不会逐出本次已绑定的块。淘汰前排空流；按 Windows 规则将导入占用计入核心的 VRAM 预算。
- 对每条输入时间线，流上等待所需的最大值。回调将读取、写入及其他流的完成依赖接回该流后返回整数 1。
  信号排入流后才向 R83 发布：输入上记录外部读取结束，输出上记录生产结束。输入释放不依赖未来的主机通知。
  回调失败时桥排空该流再归还帧；其他流的工作若尚未接回，须由回调自身先排空。销毁滤镜先排空流和释放映射，
  再释放回调及上游；已经交付的 GPU 帧仍持有其生产者依赖。
- `trace=True` 在中间帧属性中附加 6 个输入平面的观察值（先左后右，均为 RGB）。
  在真正移交前先快照并释放普通引用，避免探针本身强制复制。比较移交前后 VkBuffer 得到
  `_RSBCopyMask` 与其和 `_RSBCopiedPlanes`；多个请求可能借到同一份副本，不可直接相加。
  在单核心、单个串行滤镜内对复制项按 `(_RSBHandovers[i], _RSBBuffers[i])`（移交值、VkBuffer）去重。
  这是本滤镜实际看到的不同移交副本数，不是全局驱动命令数；不能统计其他并行滤镜竞争时生成又丢弃的副本。
  `_RSBWaits` 是合并后本对的外部等待次数，`_RSBSignal` 是本实例递增的完成值。

参考：[R83 GPU 约定](https://github.com/vapoursynth/vapoursynth/blob/R83/include/VSVulkan4.h)、
[核心移交实现](https://github.com/vapoursynth/vapoursynth/blob/R83/src/core/vscore.cpp#L691)、
[CUDA 互操作示例](https://github.com/vapoursynth/vapoursynth/blob/R83/sdk/gpu_cuda_invert_example.cu)。
