# 接入新的推理后端

如果新后端能用 NumPy 数组运行两张 ONNX 图，先复用现有的帧缓存和调度。只有需要自己管理设备内存、传输或异步执行时，才需要实现新的执行类。以下步骤修改的是 RSB 源码中的内部接口，不是对外的插件注册 API。

## 只接入新的 ONNX Runtime EP

以一个支持标准双图、同步输入输出的执行提供程序（EP）为例。用 `my_ep` 作为调用方选择的后端名，`MyExecutionProvider` 代表实际的 ORT 名称。

1. 在 [sessions.py](../packages/ort/src/rife_superboost_ort/_runtime/sessions.py) 的 `open_sessions` 中，把 `my_ep` 加入允许的后端列表并更新错误提示。不要改变 `auto` 的选择逻辑。
2. 在计算出 `padded` 后、CPU 回退之前加入以下分支。将 EP 名和配置替换为实际值；若 EP 需要加载外部库和选择设备，参考同文件的 `_migraphx_sessions`。

   ```python
   if backend == "my_ep":
       ep = "MyExecutionProvider"
       if ep not in ort.get_available_providers():
           raise RuntimeError(f"{ep} unavailable")
       providers = [(ep, {})]
       info = RuntimeInfo(standard, ep, "my_ep", padded, "Standard graph types")
       return Sessions(
           info,
           _session(standard, "encoder", padded, providers),
           _session(standard, "synthesis", padded, providers),
       )
   ```

   `_session` 会检查模型元数据、输入输出名称和类型、EP 配置以及整张图的分配情况。如果只有部分节点能在新 EP 上运行，这里会报错，而不是悄悄转到 CPU。

3. 给 `RuntimeInfo.execution` 的 `Literal` 增加 `"my_ep"`。在 [base.py](../packages/ort/src/rife_superboost_ort/_runtime/backends/base.py) 的 `create_backend` 中，把 `sessions.info.execution == "cpu"` 改为 `sessions.info.execution in ("cpu", "my_ep")`。这样两种后端都用 [HostBackend](../packages/ort/src/rife_superboost_ort/_runtime/backends/host.py)，但各自运行不同的 ORT 会话。
4. 在 [NumPy 示例](../examples/ort_numpy.py) 的 `--backend` 选项中加入 `my_ep`。如果也要通过命令行处理视频，同样更新[视频示例](../examples/ort_video.py)。直接调用 `Interpolator(..., backend="my_ep")` 不需要修改前端。

## 异步提交与异步传输

**异步提交**让前端在等待结果前继续取帧或提交下一对。即使推理接口是同步的，RSB 也能用单个工作线程按序执行请求。前端不必自己管理线程。

**异步传输**让设备在推理 A、B 时上传下一对所需的 C。仅把同步调用放到工作线程里做不到这一点。后端需要利用设备运行时提供的异步复制、执行队列和同步机制，安排缓冲区的读写顺序。能否重叠还取决于硬件和执行提供程序是否允许复制与计算并行。纯 CPU 路径没有这类设备传输。

- [CUDA 和 TensorRT](../packages/ort/src/rife_superboost_ort/_runtime/backends/gpu.py)共用上传、计算和回读三条 CUDA 流。RSB 用锁页内存暂存普通内存帧，用事件让计算等待输入就绪、回读等待合成完成。CUDA EP 在工作线程中调用同步推理接口，TensorRT EP 直接向计算流提交任务。
- [MIGraphX](../packages/ort/src/rife_superboost_ort/_runtime/backends/migraphx.py)也支持异步提交，但目前由工作线程依次上传、推理和回读。复用 B 时仍可省去 B 的上传和编码。

## 需要自管内存或异步执行时

在 `backends/` 下实现 [OrderedBackend](../packages/ort/src/rife_superboost_ort/_runtime/backends/base.py)，让 `create_backend` 为新执行模式返回该类。参考 [MIGraphX](../packages/ort/src/rife_superboost_ort/_runtime/backends/migraphx.py) 的绑定方式或 [CUDA](../packages/ort/src/rife_superboost_ort/_runtime/backends/gpu.py) 的流和事件。保留 [Interpolator](../packages/ort/src/rife_superboost_ort/_runtime/interpolator.py) 的缓存和请求管理：

- **输入槽与输出槽分开。** 构造函数接收可见尺寸 `shape=(3, H, W)`、输入槽数 `slots` 和输出槽数 `depth`。模型使用补齐后的 `sessions.info.padded_wh`，按宽、高排列。每个输入槽保存一张 FP16 RGB 帧及其 FP32 特征。
- **只编码未命中的帧。** `submit(misses, left, right, t, out)` 中的 `misses` 是待更新的 `(槽号, 像素)` 列表，可以为空。普通内存输入必须在返回前完成快照，调用方随后就能覆盖原数组。用 `left` 和 `right` 两个槽的图像与特征、FP32 插值时刻运行合成图，把结果留在 `out` 对应的输出槽。
- **按提交顺序保证读操作完成。** 调用方可以先取第二个结果。第 N 次提交完成时，前 N 次的输入读取都必须结束，因为缓存只记录每个槽的最后一个读取者。多条计算流需要汇合后再报告完成。
- **等待不等于取走结果。** `done(slot)` 只查询状态，不阻塞或启动回读。`wait(slot)` 等待并传播错误，但要保留结果供稍后领取。`collect(slot, out)` 等待完成，裁掉补齐区域，将像素写入调用方的数组或三个平面，返回后不再访问它们。`close()` 要等所有已提交的工作结束，包括提交中途失败的工作。

目前设备输入和 `device_result()` 只接受 CUDA 执行模式。若要支持其他设备，还需扩展[像素类型与流校验](../packages/ort/src/rife_superboost_ort/_runtime/pixels.py)及 `Interpolator` 的设备检查。参考 `DeviceBackend`：借出时让消费者等待合成完成，归还时让槽的下一次复用等待消费者读完。

## 验证

在仓库根目录，用已安装目标 EP 的环境执行。模型目录可以换成任一[标准导出](usage.zh-CN.md#选择模型)。

```sh
python -m pip install -e ./packages/ort
python examples/ort_numpy.py build/ort/4.25-lite --backend my_ep
python -m unittest discover -s packages/ort/tests -p test_requests.py
```

先看示例输出中的 `provider` 和 `execution`，确认选中了新后端。三个请求分别在 AB 之间插两帧、BC 之间插一帧，应得到三个有限值的 FP16 输出，尺寸均为 `(3, 99, 201)`，编码和合成各三次。

[请求测试](../packages/ort/tests/test_requests.py)默认覆盖模拟会话和 CPU，不会自动切换到新 EP。用新后端复测时，重点检查提交后立即覆盖输入、反序取回结果，以及连续提交不共享帧的两对输入。用同一组帧和插值时刻对照 CPU 输出，按目标后端的计算精度评估误差。
