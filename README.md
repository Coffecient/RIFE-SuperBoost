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

## Migrating from dev10

ORT is the only runtime developed here. It uses `rife_superboost_ort` and a
model directory instead of dev10's backend and model packages. The current
VapourSynth adapter targets 2× RGBH on VS 82+. Keep dev10 for scripts that
require RGBS, other integer factors, `skip_prop` or the 4.26 Large model.

To reproduce the old implementation, create a separate worktree at the
dev10 release commit. This also works in a clone without the
`v0.1.0.dev10` tag:

```sh
git worktree add --detach ../rsb-dev10 072ce0b
```

The commit preserves source, not local weights, SDKs or cached engines. Keep those
with the original environment for exact comparisons.

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY.md)
