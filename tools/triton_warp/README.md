# Triton AOT dense warp experiment

This is an **optional developer test**, not a playback backend. It mirrors the
two dense RGBH specializations in [fusion.cu](../../native/fusion.cu).
No model, TensorRT installation, PyTorch or private fixtures are needed. The
player and its wheels do not import Triton or load these binaries.

## Windows x64

Tested with CPython 3.13, [triton-windows 3.9.0.post30](https://pypi.org/project/triton-windows/3.9.0.post30/),
MSVC 2022, CUDA 13.2 and an RTX 4060 Laptop GPU (SM 89). The Windows wheel is a
separate compiler distribution. Use a dedicated build environment; for example,
from the repository root:

~~~powershell
py -3.13 -m venv build/triton-compiler
& ./build/triton-compiler/Scripts/python.exe -m pip install triton-windows==3.9.0.post30
& ./build/triton-compiler/Scripts/python.exe -B tools/triton_warp/compile_aot.py --sm 89
& ./tools/triton_warp/test-aot.ps1
~~~

Choose the compute capability of the GPU under test, without a decimal point.
The AOT compiler targets one architecture at a time. It emits two CUBINs,
PTX and launch constants under `build/triton-warp`. Height and width are runtime
arguments, not part of the specialization. To test a new compiler version,
check the launch ABI as well as recompiling the kernels.

The test builds [test_aot.cu](test_aot.cu) with the production CUDA source,
loads the CUBINs using the CUDA Driver API and replays them through CUDA Graphs.
It compares every byte of both the FP32 accumulated flow and FP16 HWC8 output,
including padding. Cases cover zero, fractional and out-of-bounds motion, three
timesteps, and partial row tiles. A mismatch or failed launch exits nonzero.
The executable can also be rerun directly from the output folder without Python.

## Scope

- [dense.py](dense.py) implements scale 1 and 2 only, previous scale 2 and 4
  respectively, four features per frame and dense, non-initial flow updates.
- Inputs are contiguous planar FP16 RGB and features, FP32 incoming flow,
  13-channel FP32 low-resolution state and a runtime FP32 scalar. All pointers
  must be 16-byte aligned. As in the native plugin, both spatial dimensions
  are bounded by 8192 and divisible by the previous scale.
- Both scales preserve the normalized coordinate path and explicit FP32 FMA
  order. Automatic contraction is disabled. The split between explicit FMA
  and separate multiply/add is part of the numerical contract.
- Only the kernel math is a candidate for reuse on other backends. The AOT
  target, binary format, launcher and reference test here are NVIDIA-specific.
  No AMD or Intel compatibility is claimed.
