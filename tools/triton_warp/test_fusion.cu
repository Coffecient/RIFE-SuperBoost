// SPDX-License-Identifier: MIT
// Exercise the M4 Triton ABI directly, independently of graph rewrites and TensorRT tactics.
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "reference/fusion.h"
#include "fusion_info.h"

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        std::fprintf(stderr, "CUDA driver: %d (%s)\n", int(status), message ? message : "unknown error");
        std::exit(1);
    }
}

struct Kernel {
    CUmodule module;
    CUfunction function;
    unsigned shared;

    Kernel(const char* file, const char* name, unsigned bytes) : shared(bytes) {
        check(cuModuleLoad(&module, file));
        check(cuModuleGetFunction(&function, module, name));
    }
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;
    ~Kernel() { cuModuleUnload(module); }

    void launch(int width, int height, cudaStream_t stream, void** params) const {
        check(cuLaunchKernel(function, (width + fusionTile - 1) / fusionTile, height, 1,
                             fusionThreads, 1, 1, shared, stream, params, nullptr));
    }
};

struct Kernels {
    Kernel stage{"stage8.cubin", "stage", stage8Shared};
    Kernel stage16{"stage16.cubin", "stage", stage16Shared};
    Kernel stage32{"stage32.cubin", "stage", stage32Shared};
    Kernel first{"flow8.cubin", "update_flow", flow8Shared};
    Kernel update{"flow4.cubin", "update_flow", flow4Shared};
    Kernel first16{"flow16first.cubin", "update_flow", flow16firstShared};
    Kernel next16{"flow16next.cubin", "update_flow", flow16nextShared};
    Kernel first32{"flow32first.cubin", "update_flow", flow32firstShared};
    Kernel pack8{"coarse8.cubin", "coarse", coarse8Shared};
    Kernel pack4{"coarse4.cubin", "coarse", coarse4Shared};
    Kernel pack16to8{"coarse16to8.cubin", "coarse", coarse16to8Shared};
    Kernel pack32to16{"coarse32to16.cubin", "coarse", coarse32to16Shared};
    Kernel pack8to4{"dense8to4.cubin", "dense", dense8to4Shared};
    Kernel pack4to1{"dense4to1.cubin", "dense", dense4to1Shared};
    Kernel blend{"blend1.cubin", "blend", blend1Shared};
};

template <typename T>
struct Buffer {
    T* ptr = nullptr;
    size_t count;

    explicit Buffer(size_t elements) : count(elements) { check(cudaMalloc(&ptr, count * sizeof(T))); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { cudaFree(ptr); }

    void fill(std::minstd_rand& rng, float lo, float hi, size_t offset = 0, size_t length = 0) {
        std::vector<T> data(length ? length : count - offset);
        std::uniform_real_distribution<float> random(lo, hi);
        for (T& value : data)
            value = T(random(rng));
        check(cudaMemcpy(ptr + offset, data.data(), data.size() * sizeof(T), cudaMemcpyHostToDevice));
    }

    void poison(cudaStream_t stream) { check(cudaMemsetAsync(ptr, 0xff, count * sizeof(T), stream)); }

    std::vector<T> read() const {
        std::vector<T> data(count);
        check(cudaMemcpy(data.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return data;
    }
};

template <typename T>
void exact(const char* name, const Buffer<T>& reference, const Buffer<T>& result) {
    const auto expected = reference.read(), actual = result.read();
    for (size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(float(expected[i])) || std::memcmp(&expected[i], &actual[i], sizeof(T))) {
            std::fprintf(stderr, "%s[%zu]: CUDA %.9g, Triton %.9g\n", name, i, float(expected[i]), float(actual[i]));
            std::exit(1);
        }
    }
    std::printf("  %s: %zu FP%zu values bitwise identical\n", name, expected.size(), 8 * sizeof(T));
}

void checkBlend(const Buffer<__half>& reference, const Buffer<__half>& result) {
    const auto expected = reference.read(), actual = result.read();
    size_t different = 0, nonfinite = 0;
    float maxAbs = 0.f;
    for (size_t i = 0; i < expected.size(); ++i) {
        const float a = __half2float(expected[i]), b = __half2float(actual[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++nonfinite;
            continue;
        }
        different += a != b;
        maxAbs = std::max(maxAbs, std::abs(a - b));
    }
    std::printf("  Blend: %zu/%zu different, %zu nonfinite, max_abs=%.9g\n",
                different, expected.size(), nonfinite, maxAbs);
    // CUDA expf and Triton's sigmoid may round differently. For RGB in [0,1],
    // allow at most the largest FP16 spacing below 1, on <=0.1% of samples.
    if (nonfinite || maxAbs > 1.f / 2048 || different * 1000 > expected.size())
        std::exit(1);
}

void run(const Kernels& kernels, cudaStream_t stream, int w, int h, float t, float motion) {
    std::printf("%dx%d, t=%.3f, motion=%.1f\n", w, h, t, motion);
    const int n = h * w;
    std::minstd_rand rng(83);
    Buffer<__half> a(3 * n), b(3 * n);
    Buffer<float> fa(4 * n), fb(4 * n), time(1), incoming(4 * n), last(5 * n);
    a.fill(rng, 0.f, 1.f);
    b.fill(rng, 0.f, 1.f);
    fa.fill(rng, -2.f, 2.f);
    fb.fill(rng, -2.f, 2.f);
    check(cudaMemcpy(time.ptr, &t, sizeof(t), cudaMemcpyHostToDevice));
    incoming.fill(rng, -motion, motion);
    last.fill(rng, -motion, motion, 0, 4 * n);
    last.fill(rng, -10.f, 10.f, 4 * n);
    check(cudaDeviceSynchronize());

    // The pinned AOT ABI has two unused trailing scratch pointers. Poison
    // every output with NaNs so even coincident missing stores are rejected.
    void* scratch = nullptr;
    for (int scale : {8, 16, 32}) {
        if (w % scale || h % scale)
            continue;
        const Kernel& kernel = scale == 8 ? kernels.stage : (scale == 16 ? kernels.stage16 : kernels.stage32);
        Buffer<float> stage(15 * n / (scale * scale)), refStage(stage.count);
        stage.poison(stream);
        refStage.poison(stream);
        const void* stageInputs[]{a.ptr, b.ptr, fa.ptr, fb.ptr, time.ptr};
        void* stageOutputs[]{refStage.ptr};
        check(rsb_fusion(0, {4, scale, 1, 0, 0}, stageInputs, stageOutputs, h, w, 2, stream));
        void* stageArgs[]{&a.ptr, &b.ptr, &fa.ptr, &fb.ptr, &time.ptr, &stage.ptr, &h, &w, &scratch, &scratch};
        kernel.launch(w / scale, h / scale, stream, stageArgs);
        check(cudaStreamSynchronize(stream));
        exact("StagePack", refStage, stage);
    }

    struct Coarse {
        int prev, scale, first;
        const Kernel &update, &pack;
    };
    const Coarse cases[] = {{8, 8, 1, kernels.first, kernels.pack8},
                            {8, 4, 0, kernels.update, kernels.pack4},
                            {16, 8, 1, kernels.first16, kernels.pack16to8},
                            {32, 16, 1, kernels.first32, kernels.pack32to16},
                            {16, 8, 0, kernels.next16, kernels.pack16to8}};
    for (const auto& [prev, scale, first, update, pack] : cases) {
        if (w % prev || h % prev)
            continue;
        std::printf("  Coarse %d->%d first=%d\n", prev, scale, first);
        const int low = n / (prev * prev);
        Buffer<float> raw(13 * low);
        raw.fill(rng, -motion / prev, motion / prev, 0, 4 * low);
        raw.fill(rng, -3.f, 3.f, 4 * low);
        check(cudaDeviceSynchronize());
        // FIRST deliberately receives one scalar, never a valid prior flow field.
        float* previous = first ? time.ptr : incoming.ptr;
        Buffer<float> packed(28 * n / (scale * scale)), refPacked(packed.count);
        Buffer<float> flow(4 * n), refFlow(flow.count);
        for (auto* output : {&packed, &refPacked, &flow, &refFlow})
            output->poison(stream);
        const void* inputs[]{a.ptr, b.ptr, fa.ptr, fb.ptr, previous, raw.ptr, time.ptr};
        void* outputs[]{refPacked.ptr, refFlow.ptr};
        check(rsb_fusion(1, {4, scale, prev, first, 0}, inputs, outputs, h, w, 2, stream));
        void* flowArgs[]{&previous, &raw.ptr, &flow.ptr, &h, &w, &scratch, &scratch};
        update.launch(w, h, stream, flowArgs);
        void* packArgs[]{&a.ptr, &b.ptr, &fa.ptr, &fb.ptr, &flow.ptr, &raw.ptr, &time.ptr,
                         &packed.ptr, &h, &w, &scratch, &scratch};
        pack.launch(w / scale, h / scale, stream, packArgs);
        check(cudaStreamSynchronize(stream));
        exact("flow", refFlow, flow);
        exact("pack", refPacked, packed);
    }

    // Lite's two refinement stages take rounded features and write HWC8.
    // Check all full-resolution flow pixels and all four padding lanes.
    Buffer<__half> ha(4 * n), hb(4 * n);
    ha.fill(rng, -2.f, 2.f);
    hb.fill(rng, -2.f, 2.f);
    for (int scale : {4, 1}) {
        const int prev = scale == 4 ? 8 : 4, low = n / (prev * prev);
        const Kernel& kernel = scale == 4 ? kernels.pack8to4 : kernels.pack4to1;
        Buffer<float> raw(13 * low), flow(4 * n), refFlow(flow.count);
        Buffer<__half> packed(32 * n / (scale * scale)), refPacked(packed.count);
        raw.fill(rng, -motion / prev, motion / prev, 0, 4 * low);
        raw.fill(rng, -3.f, 3.f, 4 * low);
        check(cudaDeviceSynchronize());
        flow.poison(stream);
        refFlow.poison(stream);
        packed.poison(stream);
        refPacked.poison(stream);
        const void* inputs[]{a.ptr, b.ptr, ha.ptr, hb.ptr, incoming.ptr, raw.ptr, time.ptr};
        void* outputs[]{refPacked.ptr, refFlow.ptr};
        check(rsb_fusion(1, {4, scale, prev, 0, 1}, inputs, outputs, h, w, 2, stream));
        if (scale == 4) {
            void* params[]{&incoming.ptr, &raw.ptr, &flow.ptr, &h, &w, &scratch, &scratch};
            kernels.update.launch(w, h, stream, params);
        }
        void* packArgs[]{&a.ptr, &b.ptr, &ha.ptr, &hb.ptr, &incoming.ptr, &raw.ptr, &time.ptr,
                         &packed.ptr, &flow.ptr, &h, &w, &scratch, &scratch};
        kernel.launch(w / scale, h / scale, stream, packArgs);
        check(cudaStreamSynchronize(stream));
        exact(scale == 4 ? "8->4 flow" : "4->1 flow", refFlow, flow);
        exact(scale == 4 ? "8->4 HWC8" : "4->1 HWC8", refPacked, packed);
    }

    Buffer<__half> blend(3 * n), refBlend(blend.count);
    blend.poison(stream);
    refBlend.poison(stream);
    const void* blendInputs[]{a.ptr, b.ptr, incoming.ptr, last.ptr};
    void* blendOutputs[]{refBlend.ptr};
    check(rsb_fusion(2, {4, 1, 1, 0, 1}, blendInputs, blendOutputs, h, w, 2, stream));
    void* blendArgs[]{&a.ptr, &b.ptr, &incoming.ptr, &last.ptr, &blend.ptr, &h, &w, &scratch, &scratch};
    kernels.blend.launch(w, h, stream, blendArgs);
    check(cudaStreamSynchronize(stream));
    checkBlend(refBlend, blend);
}
}  // namespace

int main() {
    cudaDeviceProp gpu{};
    check(cudaGetDeviceProperties(&gpu, 0));
    if (gpu.major * 10 + gpu.minor != fusionSM) {
        std::fprintf(stderr, "Expected SM %d, got %d.%d\n", fusionSM, gpu.major, gpu.minor);
        return 1;
    }
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    Kernels kernels;
    run(kernels, stream, 128, 128, .25f, 0.f);
    run(kernels, stream, 136, 72, .75f, 512.f);
    run(kernels, stream, 416, 224, .75f, 512.f);
    run(kernels, stream, 384, 256, .5f, 1.f);
    run(kernels, stream, 1032, 384, .375f, 12.f);
    check(cudaStreamDestroy(stream));
    std::puts("PASS: stage and coarse bitwise identical; finite blend within absolute error and count limits.");
}
