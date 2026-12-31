# RIFE-SuperBoost

> Same GPU. How much faster can we go?

RIFE-SuperBoost interpolates video frames with ONNX Runtime (ORT). Give it two
frames and a time between them. It encodes each frame once, reuses features
across adjacent pairs, and lets you submit the next pair before collecting the
previous result.

[中文使用指南](packages/ort/README.zh-CN.md) · [NumPy example](examples/ort_numpy.py) · [VapourSynth](examples/ort_vapoursynth.vpy) · [OpenCV and PyAV](examples/ort_video.py)

## Run on CPU

Use Python 3.11+ and a [standard model directory](packages/ort/README.zh-CN.md#选择模型)
containing `encoder.onnx`, `synthesis.onnx` and `export.json`. Models are not
bundled with the Python package. From the repository root, in a fresh environment:

```sh
python -m pip install "./packages/ort[cpu]"
python examples/ort_numpy.py build/ort/4.25-lite --backend cpu
```

If you need to build the model, use the [exporter](tools/optimize/export_ort.py)
with the [original checkpoint](models/manifest.json) in a separate
[export environment](tools/requirements-ort.txt). No checkpoint is downloaded
automatically.

## Acceleration

With an existing ORT GPU installation, install `./packages/ort` without the
`cpu` extra. CPU, CUDA and experimental AMD MIGraphX use the standard graphs.
[TensorRT fusion](tools/triton_warp/README.md#build-the-optional-runtime-bundle)
uses a separate bundle derived from the same graphs. See the
[backend requirements](packages/ort/README.zh-CN.md#选择执行路径) and the optional
[VapourSynth R83 GPU bridge](tools/ort_vs_gpu/README.zh-CN.md).

## Development

This checkout is self-contained. Keep the original model assets under
`models/assets/` and the optional Windows TensorRT SDK under
`.dep/tensorrt/cu13/TensorRT-10.16.1.11/`, or pass its location explicitly.
No sibling checkout is required.

Use the standard ONNX pair as the baseline for new optimizations. Compare
the same frames and timesteps, and use the [runtime check](tools/check_ort_runtime.py)
to verify frame order and output against independent ORT session calls.
Historical measurements are for context only.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
