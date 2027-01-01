# 接入新的前端

前端负责取帧、色彩转换和输出时间戳。RSB 负责缓存特征、调度推理和交付插帧。
用公开的 `Frame` 和 `Interpolator` 就能接入，不需要调用具体后端。

## 从三帧开始

先[准备模型](usage.zh-CN.md#选择模型)并[安装 CPU 运行时](usage.zh-CN.md#cpu)。在仓库根目录运行下面的例子。
这里用三张 RGB 图像模拟解码器，输入和输出都是 `uint8[H,W,3]`。实际接入时，
把 `images` 换成前端读出的帧，按 A、AB、B、BC、C 的顺序交给输出端。

```python
import numpy as np
from rife_superboost_ort import Frame, Interpolator


def as_frame(source, index, rgb):
    pixels = np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.float16)
    pixels /= 255
    return Frame((source, index), pixels)


def as_rgb(pixels):
    rgb = pixels.transpose(1, 2, 0).astype(np.float32)
    return np.rint(np.clip(rgb, 0, 1) * 255).astype(np.uint8)


images = [np.full((73, 113, 3), value, dtype=np.uint8) for value in (40, 100, 160)]
height, width = images[0].shape[:2]
a, b, c = (as_frame("clip-1", i, rgb) for i, rgb in enumerate(images))
with Interpolator("build/ort/4.25-lite", width=width, height=height, backend="cpu") as rsb:
    ab = rsb.submit(a, b, 0.5)
    bc = rsb.submit(b, c, 0.5)
    first, second = ab.result(), bc.result()
    assert np.isfinite(first).all() and np.isfinite(second).all()
    output = [images[0], as_rgb(first), images[1], as_rgb(second), images[2]]
    assert all(frame.shape == images[0].shape and frame.dtype == np.uint8 for frame in output)
    assert (rsb.stats.encodes, rsb.stats.syntheses, rsb.stats.hits) == (3, 2, 1)
```

两个请求只编码三次，因为 BC 复用了 B。连续倍帧时，取回 AB 后就可以提交 CD，
再取回 BC。若前端每次只需要一张插帧，直接用 `rsb.interpolate(a, b, 0.5)`。
对于不等间隔的时间戳，按 `t = (目标时刻 - 左帧时刻) / (右帧时刻 - 左帧时刻)` 计算插值位置。
只提交转成 FP32 后仍在 (0, 1) 内的时刻；端点直接返回原帧。

## 帧和请求的生命周期

- **实例**：同一线程驱动一个实例，整个片段共用它。宽高固定，尺寸变化时重建。
- **帧标识**：用可哈希的 key 标识像素内容。切换片源或修改色彩转换时更新标识。
  不要用循环复用的缓冲区地址作为 key，缓存命中时 RSB 不会再次读取像素。
- **普通内存**：输入是 `float16[3,H,W]` 或三个独立的 `float16[H,W]` 平面，顺序为 R、G、B。保持像素稳定直到
  `submit` 返回，此后可复用输入缓冲区。`result()` 返回调用方拥有的数组，
  也可用 `result(out)` 写入可写、同尺寸同类型的输出缓冲区。
- **请求**：最多保留两个未领取的结果。每个请求只领取一次；不再需要时调用
  `discard()`，无需回读。退出上下文会等待并放弃未领取的结果。
- **CUDA**：设备输入用 `CudaPixels(data, producer)` 标明生产流，提交后可在该流上排队复用。
  用 `with request.device_result(consumer) as rgb:` 在消费流上借用只读结果。
  不要在退出后继续使用借出的视图。详见[设备内存交接](usage.zh-CN.md#谁可以复用内存)。

## 验证接入

除了上面的三帧检查，再用同一组输入比较同步调用和流水提交的结果。
用不同颜色的帧复用同一块输入缓冲区，确认输出跟随内容而不是地址变化。
切换片源后从帧号 0 重新开始，检查旧片源的特征没有被误用。

参考实现：[NumPy](../examples/ort_numpy.py) · [OpenCV 和 PyAV](../examples/ort_video.py) ·
[VapourSynth](../examples/ort_vapoursynth.vpy) · [请求生命周期测试](../packages/ort/tests/test_requests.py)
