# TensorRT benchmarks

[Overview](../README.md) · [中文首页](../README.zh-CN.md) · [Run on your GPU](#run-on-your-gpu)

## Comparison with direct TensorRT

The earlier VapourSynth integration, dev10, called TensorRT directly. In a
side-by-side test on December 30, 2026, RSB-ORT matched its throughput with
RIFE 4.25 Scale8 (Coarse012). Both runtimes took RGBH frames from ordinary
host memory and returned new frames to host memory.

| Runtime | 1080p new frames/s | 1440p new frames/s |
|:--------|------------------:|------------------:|
| dev10 · TensorRT, CUDA Graph and lookahead | 68.3 | 37.7 |
| RSB-ORT · TensorRT EP, six fusions, two requests in flight | 69.8 | 39.7 |

Windows x64, RTX 4060 Laptop GPU, CUDA 13, TensorRT 10.16.1.11 and ORT 1.26.0.
Both paths looped over the same 16 frames with the first left frame already
encoded. Each path ran two rounds, each with 16 warm-up pairs and 96 timed
pairs. The figures include host copies and GPU transfers, not decoding,
color conversion or display. This compares complete interpolation runtimes,
not the overhead of ORT alone: the engines, kernels and scheduling differ.
This earlier comparison is separate from the December 31 measurements below.

## What does pipelining buy?

On the RTX 4060 Laptop GPU, RIFE 4.25 Scale8 delivered **24.6% more frames at
1080p** and **22.4% more at 1440p** when the caller submitted the next pair
before collecting the previous result. Both modes used the same TensorRT
engines and reused the shared frame's features.

- **Sequential:** submit AB, collect AB, then submit BC. Use this when you need
  each result immediately.
- **Pipelined:** submit AB and BC, collect AB, then submit CD. This lets RSB
  overlap host transfers with GPU work when more frames are available.

### Throughput

New frames per second, including uploads and readback to ordinary host memory.
Each row compares the two submission patterns within one session per resolution.

| Model ID | 1080p sequential | 1080p pipelined | 1440p sequential | 1440p pipelined |
|:---------|-----------------:|----------------:|-----------------:|----------------:|
| `4.25-scale8` | 55.2 | **68.8** | 31.9 | **39.1** |
| `4.26-scale8` | 56.3 | **68.6** | 31.2 | **39.6** |
| `4.25` | 59.8 | **74.0** | 32.2 | **41.2** |
| `4.26` | 52.7 | **73.4** | 30.4 | **41.2** |
| `4.25-lite` | 75.9 | **98.8** | 42.9 | **55.7** |

### Time to result and delivery cadence

With two requests in flight, each request can wait longer even as results
arrive more frequently. For example, at 1440p the median wait for a Scale8
request was **50.76 ms**, while RSB delivered one new frame every **25.58 ms**
on average.

| 4.25 Scale8 | Mode | Total time / new frame | Submit to result (P50) | Gap between results (P99) |
|:------------|:-----|-----------------------:|-----------------------:|--------------------------:|
| 1080p | Sequential | 18.11 ms | 18.05 ms | 19.08 ms |
| 1080p | Pipelined | 14.53 ms | 28.92 ms | 15.09 ms |
| 1440p | Sequential | 31.32 ms | 31.29 ms | 31.96 ms |
| 1440p | Pipelined | 25.58 ms | 50.76 ms | 26.35 ms |

## Test setup

- **2026-12-31 · Windows x64 · GeForce RTX 4060 Laptop GPU** (8 GiB, SM 89, clocks unlocked).
- **ONNX Runtime GPU 1.26.0** for CUDA 13, TensorRT 10.16.1.11, TF32 disabled.
  Each model uses its own Coarse012 mixed-precision export and [six-site fusion bundle](../tools/triton_warp/README.md#build-the-optional-runtime-bundle).
- **Input:** 16 consecutive frames of Netflix *FoodMarket2*, starting at 0.75 s.
  Center crop to 3840 × 2160, bicubic resize to 1920 × 1080 or 2560 × 1440,
  then convert limited-range BT.709 to planar FP16 RGB. The runtime pads to
  1920 × 1152 or 2560 × 1536.
- **Timing:** load cached engines in a fresh process for each model and size.
  For each mode, warm up on 16 pairs and time one pass of 48 pairs, from the
  first submission through the last result. The input loops with fresh frame
  IDs. Every timed pair encodes one new frame and synthesizes one midpoint.
  Engine building, decoding, color conversion and display happen outside the timer.

## Run on your GPU

Follow the [TensorRT setup](../README.md#cuda-13-and-tensorrt) for the model you
want to measure. Save consecutive RGB frames as a NumPy `float16[N,3,H,W]`
array in the 0–1 range. Use at least three frames; the example below reads
`frames-1440.npy` from the repository root.

```powershell
$model = '4.25-scale8'
$source = python -c "from rsb import installed_model; print(installed_model('$model'))"
$env:NVIDIA_TF32_OVERRIDE = '0'
python tools/check_ort_runtime.py $source --backend tensorrt `
    --cache-dir build/ort/cache `
    --frames frames-1440.npy --runs 48 --json "build/ort/$model-1440.json"
```

The [runtime check](../tools/check_ort_runtime.py) verifies output against
independent ORT session calls before timing both modes. In the JSON report,
`host` contains one entry per depth: `1` for sequential and `2` for pipelined.
Compare `fps`, `latency_p50_ms` and `interval_p99_ms` on the same input.
For a warm-cache comparison, repeat the command after the initial engine build.
