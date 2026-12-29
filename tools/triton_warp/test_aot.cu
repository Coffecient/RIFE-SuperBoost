// SPDX-License-Identifier: MIT
// Compare the precompiled Triton kernels to the production CUDA path. No TensorRT, Python or model required.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "../../native/fusion.h"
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

void run(CUfunction kernel, cudaStream_t stream, int scale, int w, int h, float t, float displacement) {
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
    void* params[]{&a.ptr, &b.ptr, &fa.ptr, &fb.ptr, &incoming.ptr, &raw.ptr, &time.ptr,
                   &pack.ptr, &flow.ptr, &h, &w, &scratch, &scratch};
    cudaGraph_t graph;
    cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(cuLaunchKernel(kernel, (w / scale + tile - 1) / tile, h / scale, 1, threads, 1, 1, sharedBytes[scale],
                         stream, params, nullptr));
    check(cudaStreamEndCapture(stream, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    refFlow.compare(flow, "FP32 flow");
    refPack.compare(pack, "packed HWC8");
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
        CUfunction kernel;
        check(cuModuleLoad(&module, s == 1 ? "dense1.cubin" : "dense2.cubin"));
        check(cuModuleGetFunction(&kernel, module, "dense"));
        run(kernel, stream, s, 128, 128, .25f, 0.f);
        run(kernel, stream, s, 132, 68, .75f, 512.f);
        run(kernel, stream, s, 384, 256, .5f, 1.f);
        run(kernel, stream, s, 640, 384, .5f, 12.f);
        check(cuModuleUnload(module));
    }
    check(cudaStreamDestroy(stream));
    std::puts("PASS: AOT graph replay matches CUDA bitwise for FP32 flow and packed HWC8.");
}
