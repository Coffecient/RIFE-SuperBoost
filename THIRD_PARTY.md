# Third-party notices

## Practical-RIFE

The [reference network](tools/export/reference.py) adapts the inference
network and warp implementation from
[hzwer/Practical-RIFE](https://github.com/hzwer/Practical-RIFE), including
the network definitions shipped with the model archives listed in
[the asset manifest](models/manifest.json). Copyright (c) 2021 hzwer.
The [complete MIT notice](models/licenses/practical-rife/LICENSE) applies
to the original code and model weights.

The reference removes training helpers and the process-global warp-grid
cache. The [optimized network](tools/optimize/network.py) derives from that
reference. Its sparse sampling, feature reuse, coefficient rearrangement
and mixed-precision paths are project transformations of the official model.
The [ORT exporter](tools/optimize/export_ort.py) produces an encoder and a
synthesis graph. Both standard and fused graphs remain derivatives of the
upstream model. Distribute the upstream MIT notice with them; the exporter
copies it as `LICENSE.Practical-RIFE`.

The manifest records source locations, sizes and SHA-256 digests for the
original assets. The [HolyWu vs-rife license](models/licenses/holywu-vs-rife/LICENSE)
is retained for provenance only. The exporter does not use its implementation
or a community ONNX graph.

## Runtime and development dependencies

NumPy and ONNX Runtime are installed separately. Optional integrations use
VapourSynth, OpenCV, PyAV, PyTorch and vendor execution providers. Model
export and acceleration builds may also require ONNX, Triton, CUDA, TensorRT
or Vulkan headers. These dependencies retain their own licenses and are not
vendored in this source tree.

The [TensorRT 10.16.1.11 license snapshot](docs/licenses/TensorRT-10.16.1.11-LICENSE.txt)
comes from NVIDIA's Windows `tensorrt-cu13-libs` wheel. The optional
[TensorRT plugin](tools/triton_warp/trt_warp.cpp) uses the TensorRT and CUDA
driver APIs. NVIDIA SDKs and runtime libraries are supplied separately; the
project's MIT license does not apply to them.
