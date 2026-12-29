# RIFE-SuperBoost

> Same GPU. How much faster can we go?

A RIFE-based video frame interpolation package for VapourSynth, accelerated by NVIDIA TensorRT.

**Status: in development · `0.1.0.dev10`**

For buffered playback, see the [SynthFilter example](examples/synthfilter.vpy)
and the [TensorRT backend notes](packages/backend-tensorrt/README.md).
The example uses the [4.25-scale8 model](packages/models/4.25-scale8/) with
`coarse012`. It expects installed packages by default; set the three directory
options in a local copy to use a private installation, SDK or engine cache.

## Project layout

- [Core](packages/core/) owns the VapourSynth API and backend discovery.
- [TensorRT backend](packages/backend-tensorrt/) packages the Python adapter and private Windows binaries. Their [C++/CUDA sources](native/) are built with CMake, not compiled during pip installation.
- [Model packages](packages/models/) distribute individual models; the [model manifests](models/) describe their assets and variants.
- [Tools](tools/) handle model export, native builds and packaging. See [examples](examples/) for playback scripts.

## Native dependencies

Keep local SDKs and downloaded sources in `.dep/<library>/[<variant>/]<versioned-directory>/`.
Use lowercase library names and keep the version in the extracted directory name.
Reserve `build/` for generated files and binaries. Both directories are ignored by Git.

| Local directory | Provisioning |
| --- | --- |
| `.dep/tensorrt/cu13/TensorRT-10.16.1.11/` | Extract the official Windows x64 SDK for CUDA 13.2 into `.dep/tensorrt/cu13/`. |
| `.dep/cli11/CLI11-2.7.2/` | CMake downloads the [CLI11 source archive](https://github.com/CLIUtils/CLI11/releases/tag/v2.7.2) into `.dep/cli11/`, verifies its SHA-256, and extracts it. |

Run [build-native.ps1](tools/build-native.ps1) to build in `build/tensorrt/cu13/`
and stage the binaries for [wheel packaging](tools/build-wheels.ps1). Pass
`-TensorRTRoot` to use another SDK or `-CudaRoot` to override `CUDA_PATH`.
For offline builds, place `CLI11-2.7.2-Source.zip` in `.dep/cli11/` or set the
CMake cache variable `FETCHCONTENT_SOURCE_DIR_CLI11` to an extracted source tree.
CLI11 is header-only and used only by the engine builder.

Run [test-fusion.ps1](tools/test-fusion.ps1) for a standalone CUDA check of
dense and general Warp dispatch, graph replay, and bitwise output (including
HWC8 padding). The [pre-optimization snapshot](docs/teaching/warp-before-dense/README.zh-CN.md)
is teaching material only and is not compiled into the backend.
The [Triton AOT experiment](tools/triton_warp/README.md) compares the same
two dense stages with CUDA. It is separate from the player and its dependencies.

Run `python -m unittest tools.test_engine_cache` for profile and cache tests
without a GPU. After staging, run `python -m unittest tools.test_builder_cli`
for CLI validation and the GPU probe. With VapourSynth and the model assets
installed, set `RSB_TEST_GPU=1` to include native playback tests in
`python -m unittest tools.test_lookahead`. Set `TENSORRT_ROOT` for a non-default SDK.

Development notes and evaluation evidence live outside this source checkout.
They are not needed to build or package the project.
