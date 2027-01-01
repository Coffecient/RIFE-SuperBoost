# 接入新模型和自定义算子

RSB 把单帧编码和双帧合成分成两张 ONNX 图。保留这两张图的输入输出约定，就能换模型或优化算子而不用改前端。下面介绍如何在源码中扩展；运行时不会自动注册任意 ONNX 文件或插件。

## 新模型：先跑通标准双图

以与 RIFE 4.26 结构相同、只换了权重的模型为例。给它一个新 ID（如 `my-rife`），不要覆盖现有模型。

1. 在[模型清单](../models/manifest.json)中参照 4.26 添加条目，填写实际权重路径、大小、SHA-256 和参考配置。[权重加载器](../tools/export/assets.py)会核对文件和参数结构。如果只想调整推理尺度，参照 [Scale8 配置](../models/inference-profiles.json)复用原始权重；新尺度还要同步修改 `read_prepared_models` 的校验。
2. 在[模型契约](../packages/ort/src/rife_superboost_ort/_runtime/models.py)的 `SUPPORTED` 中加入新规格。对于这个例子，在现有规格列表中增加 `replace(SCALE8, model_id="my-rife", scales=_ORIGINAL)`，沿用 4.26 的五级尺度、128 像素对齐和卷积精度分配。若结构不同，先适配[参考网络构建](../tools/export/assets.py)和[优化网络](../tools/optimize/network.py)，再按实际图更新规格和[导出检查](../tools/optimize/export_ort.py)。
3. 用[导出环境](../tools/requirements-ort.txt)在仓库根目录运行第一条命令，再用安装了本地 RSB 和 CPU 版 ONNX Runtime 的环境运行第二条：

   ```sh
   python tools/optimize/export_ort.py --model my-rife
   python tools/check_ort_runtime.py build/ort/my-rife --backend cpu
   ```

导出器用 PyTorch 结果校验两张图，生成 `encoder.onnx`、`synthesis.onnx` 和 `export.json`。运行时会核对图的散列、元数据和[会话绑定](../packages/ort/src/rife_superboost_ort/_runtime/sessions.py)。标准图使用 ONNX opset 16，空间维度为动态的 `height`、`width`，对应右侧和底部补零后的尺寸。

| 图 | 输入 | 输出 |
|:---|:---|:---|
| 编码 | `image` | `feature` |
| 合成 | `image0`、`image1`、`feature0`、`feature1`、`timestep` | `output` |

图像和输出是 FP16 RGB `[1,3,H,W]`，特征是 FP32 `[1,4,H,W]`，插值时刻是 FP32 `[1,1,1,1]`。例如，4.26 Large 有 16 个特征通道，仅添加模型 ID 不够，还要调整导出检查和 [GPU 特征缓冲区](../packages/ort/src/rife_superboost_ort/_runtime/backends/gpu.py)等依赖通道数的代码。

验证通过后，参照 [4.26 的发行配置](../packages/models/4.26/pyproject.toml)新建 `packages/models/my-rife/pyproject.toml`，
将发行名和 Python 包名分别改为 `rife-superboost-model-my-rife` 和 `rife_superboost_model_my_rife`。
在[根配置](../pyproject.toml)中添加对应的模型 extra，然后用[模型打包脚本](../tools/build_model_wheels.py)生成 wheel：

```sh
python tools/build_model_wheels.py --model my-rife
```

使用该包的运行时也需要包含新增的模型规格。模型包只分发标准图，不会修改已安装的运行时。

## 自定义算子：以 TensorRT 的 WarpBlend 为例

保留标准双图供 CPU、CUDA 和 MIGraphX 使用。TensorRT 的融合包从标准图派生，复用编码图，只改写合成图。这里用的是 TensorRT 插件，不是 ONNX Runtime 的 CUDA 自定义算子。

1. **确定子图边界。** [图改写脚本](../tools/triton_warp/prepare_m4.py)把末尾的采样和混合替换成 `WarpBlend`，输入为两张原图、最终光流和混合掩码的原始值（Sigmoid 之前），输出仍为 `output`。新模型要逐一核对切点、张量类型及下游用途，再把已审查的合成图 SHA-256 加入 [SYNTHESIS_SHA256](../tools/triton_warp/prepare_ort.py)。导出器改变节点名或布局时也要重新检查。
2. **实现并注册插件。** 参考 [Triton 内核](../tools/triton_warp/ends.py)和 [TensorRT 适配器](../native/trt_warp/trt_warp.cpp)。插件名称、命名空间 `rife_superboost` 和版本 `1` 必须与图节点一致。按调用方提供的 CUDA 流启动内核，保持张量布局和精度约定。
3. **更新校验并打包。** 如果只替换内核实现，保留原有接口即可。若增删融合点，需同步修改图改写、[模型契约](../packages/ort/src/rife_superboost_ort/_runtime/models.py)中的融合计数及[插件打包检查](../tools/triton_warp/prepare_m4.py)。当前运行时只接受完整的六处融合。按[构建指南](../tools/triton_warp/README.md#build-the-optional-runtime-bundle)编译目标 GPU 的 DLL，用 `--runtime` 打包，并在新进程中验证：

   ```sh
   python tools/check_ort_runtime.py build/ort/my-rife --backend tensorrt --acceleration build/ort/trt-fused/my-rife
   ```

该检查比较 RSB 与直接调用同一组 ORT 会话的结果，不能单独证明融合算子正确。验证算子时，还要用相同输入和插值时刻对照标准 CUDA 图，检查像素误差，尤其是边缘和补零区域。
