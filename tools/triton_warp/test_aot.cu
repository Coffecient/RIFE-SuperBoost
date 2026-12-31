// SPDX-License-Identifier: MIT
// Compare the precompiled Triton kernels to the CUDA reference. No TensorRT, Python or model required.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <random>
#include <vector>

#include "reference/fusion.h"
#include "kernel_info.h"

namespace {
void check(cudaError_t result) {
    if (result != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(result));
        std::exit(1);
    }
}

void check(CUresult result) {
    if (result != CUDA_SUCCESS) {
        const char* msg = nullptr;
        cuGetErrorString(result, &msg);
        std::fprintf(stderr, "CUDA driver: %d (%s)\n", int(result), msg ? msg : "unknown error");
        std::exit(1);
    }
}

struct Buffer {
    void* ptr = nullptr;
    size_t bytes;

    explicit Buffer(size_t size) : bytes(size) { check(cudaMalloc(&ptr, bytes)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }

    template <typename T>
    void fill(std::minstd_rand& rng, float range) {
        std::vector<T> data(bytes / sizeof(T));
        for (auto& value : data)
            value = T((2.f * float(rng()) / rng.max() - 1.f) * range);
        check(cudaMemcpy(ptr, data.data(), bytes, cudaMemcpyHostToDevice));
    }

    void compare(const Buffer& other, const char* label) const {
        std::vector<unsigned char> a(bytes), b(bytes);
        check(cudaMemcpy(a.data(), ptr, bytes, cudaMemcpyDeviceToHost));
        check(cudaMemcpy(b.data(), other.ptr, bytes, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < bytes; ++i) {
            if (a[i] != b[i]) {
                std::fprintf(stderr, "%s at byte %zu: CUDA %02x, Triton %02x\n", label, i, a[i], b[i]);
                std::exit(1);
            }
        }
    }
};

struct Kernels {
    CUfunction hwc8;
#ifdef RSB_CHECK_PLANAR
    CUfunction planar;
#endif
};

#ifdef RSB_CHECK_PLANAR
void compare_planar(const Buffer& hwc8, const Buffer& planar, int pixels) {
    // Compare the FP16 bit patterns, ignoring only the four padding lanes of each CUDA pixel.
    std::vector<std::uint16_t> expected(32 * pixels), actual(28 * pixels);
    check(cudaMemcpy(expected.data(), hwc8.ptr, hwc8.bytes, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(actual.data(), planar.ptr, planar.bytes, cudaMemcpyDeviceToHost));
    for (int c = 0; c < 28; ++c) {
        for (int p = 0; p < pixels; ++p) {
            const auto a = expected[p * 32 + c], b = actual[c * pixels + p];
            if (a != b) {
                std::fprintf(stderr, "NCHW channel %d pixel %d: CUDA %04x, Triton %04x\n",
                             c, p, unsigned(a), unsigned(b));
                std::exit(1);
            }
        }
    }
}
#endif

void run(const Kernels& kernels, cudaStream_t stream, int scale, int w, int h, float t, float displacement) {
    const int prev = 2 * scale, n = w * h, low = n / (prev * prev);
    std::printf("Scale %d, %dx%d, t=%.3f, displacement=%.1f\n", scale, w, h, t, displacement);
    std::minstd_rand rng(83);
    Buffer a(6 * n), b(6 * n), fa(8 * n), fb(8 * n), incoming(16 * n), raw(52 * low), time(sizeof(t));
    for (auto* src : {&a, &b, &fa, &fb})
        src->fill<__half>(rng, 2.f);
    incoming.fill<float>(rng, displacement);
    raw.fill<float>(rng, 3.f);
    if (displacement == 0.f) {
        check(cudaMemset(incoming.ptr, 0, incoming.bytes));
        check(cudaMemset(raw.ptr, 0, 4 * low * sizeof(float)));
    }
    check(cudaMemcpy(time.ptr, &t, sizeof(t), cudaMemcpyHostToDevice));
    Buffer pack(64 * n / (scale * scale)), flow(16 * n), refPack(pack.bytes), refFlow(flow.bytes);
    // Poison outputs differently to catch missing stores, including padding.
    for (auto* dst : {&pack, &flow})
        check(cudaMemsetAsync(dst->ptr, 0x55, dst->bytes, stream));
    for (auto* dst : {&refPack, &refFlow})
        check(cudaMemsetAsync(dst->ptr, 0xaa, dst->bytes, stream));
    const void* inputs[]{a.ptr, b.ptr, fa.ptr, fb.ptr, incoming.ptr, raw.ptr, time.ptr};
    void* outputs[]{refPack.ptr, refFlow.ptr};
    check(rsb_fusion(1, {4, scale, prev, 0, 1}, inputs, outputs, h, w, 2, stream));
    check(cudaStreamSynchronize(stream));

    // The pinned Triton ABI appends global/profile scratch pointers. Compilation checked both sizes are zero.
    void* scratch = nullptr;
    auto replay = [&](CUfunction kernel, unsigned shared, Buffer& output) {
        void* params[]{&a.ptr, &b.ptr, &fa.ptr, &fb.ptr, &incoming.ptr, &raw.ptr, &time.ptr,
                       &output.ptr, &flow.ptr, &h, &w, &scratch, &scratch};
        cudaGraph_t graph;
        cudaGraphExec_t executable;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        check(cuLaunchKernel(kernel, (w / scale + tile - 1) / tile, h / scale, 1, threads, 1, 1, shared,
                             stream, params, nullptr));
        check(cudaStreamEndCapture(stream, &graph));
        check(cudaGraphInstantiate(&executable, graph, 0));
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        check(cudaGraphExecDestroy(executable));
        check(cudaGraphDestroy(graph));
    };
    replay(kernels.hwc8, sharedBytes[scale], pack);
    refFlow.compare(flow, "FP32 flow");
    refPack.compare(pack, "packed HWC8");
#ifdef RSB_CHECK_PLANAR
    const int pixels = n / (scale * scale);
    Buffer planar(28 * pixels * sizeof(__half));
    // Do not let the previous launch mask a missing flow store.
    check(cudaMemsetAsync(flow.ptr, 0x55, flow.bytes, stream));
    check(cudaMemsetAsync(planar.ptr, 0x55, planar.bytes, stream));
    replay(kernels.planar, planarSharedBytes[scale], planar);
    refFlow.compare(flow, "NCHW FP32 flow");
    compare_planar(refPack, planar, pixels);
#endif
}
}  // namespace

int main() {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major * 10 + gpu.minor != targetSM) {
        std::fprintf(stderr, "Recompile with --sm %d%d for %s\n", gpu.major, gpu.minor, gpu.name);
        return 1;
    }
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (int s : {1, 2}) {
        CUmodule module;
        Kernels kernels{};
        check(cuModuleLoad(&module, s == 1 ? "dense1.cubin" : "dense2.cubin"));
        check(cuModuleGetFunction(&kernels.hwc8, module, "dense"));
#ifdef RSB_CHECK_PLANAR
        CUmodule planarModule;
        check(cuModuleLoad(&planarModule, s == 1 ? "planar1.cubin" : "planar2.cubin"));
        check(cuModuleGetFunction(&kernels.planar, planarModule, "dense"));
#endif
        run(kernels, stream, s, 128, 128, .25f, 0.f);
        run(kernels, stream, s, 132, 68, .75f, 512.f);
        run(kernels, stream, s, 384, 256, .5f, 1.f);
        run(kernels, stream, s, 640, 384, .5f, 12.f);
#ifdef RSB_CHECK_PLANAR
        check(cuModuleUnload(planarModule));
#endif
        check(cuModuleUnload(module));
    }
    check(cudaStreamDestroy(stream));
    std::puts("PASS: AOT graph replay matches CUDA bitwise for FP32 flow and packed HWC8.");
#ifdef RSB_CHECK_PLANAR
    std::puts("PASS: planar AOT graph replay matches CUDA bitwise for FP32 flow and 28-channel NCHW.");
#endif
}
