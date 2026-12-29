// SPDX-License-Identifier: MIT
// Standalone CUDA regression test. Include the implementation so the original
// two-kernel path is available as an oracle without a production test switch.
#include "../native/fusion.cu"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Buffer {
    unsigned char* data;

    explicit Buffer(size_t size) { check(cudaMalloc(&data, size)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() { check(cudaFree(data)); }
};

// Different per-channel data and subpixel motion, including displacements
// outside every edge. Fill host-side so no other CUDA kernels are needed.
void fill(Buffer& buffer, int count, int bytes, int seed, float range) {
    std::minstd_rand random(seed);
    std::vector<float> values(count);
    for (float& value : values)
        value = range * (float(random()) / random.max() * 2.f - 1.f);
    if (bytes == 2) {
        std::vector<__half> halves(values.begin(), values.end());
        check(cudaMemcpy(buffer.data, halves.data(), count * 2, cudaMemcpyHostToDevice));
    } else {
        check(cudaMemcpy(buffer.data, values.data(), count * 4, cudaMemcpyHostToDevice));
    }
}

void compare(const char* label, const void* expected, const void* actual, int size) {
    std::vector<unsigned char> a(size), b(size);
    check(cudaMemcpy(a.data(), expected, size, cudaMemcpyDeviceToHost));
    check(cudaMemcpy(b.data(), actual, size, cudaMemcpyDeviceToHost));
    for (int i = 0; i < size; ++i) {
        if (a[i] != b[i]) {
            std::fprintf(stderr, "%s mismatch at byte %d: expected %02x, got %02x\n", label, i, a[i], b[i]);
            std::exit(1);
        }
    }
}

void run(cudaStream_t stream, const char* name, bool dense, int w, int h, RsbFusion f, int rgb = 2, int offset = 0) {
    std::printf("%s (%dx%d, %d -> %d)\n", name, w, h, f.previous_scale, f.scale);
    const int n = w * h, features = n * f.features, neural = f.half ? 2 : 4;
    const int previous = f.first ? 4 : n * 4, raw = 13 * (w / f.previous_scale) * (h / f.previous_scale);
    const int pixels = (w / f.scale) * (h / f.scale), channels = 20 + 2 * f.features;
    const int packedBytes = pixels * (f.half ? ((channels + 7) / 8) * 8 : channels) * neural;
    const int flowBytes = n * 4 * 4;

    Buffer a(n * 3 * rgb), b(n * 3 * rgb), fa(features * neural), fb(features * neural);
    Buffer prev(previous * 4), state(raw * 4), time(4);
    fill(a, n * 3, rgb, 1, 1.f);
    fill(b, n * 3, rgb, 2, 1.f);
    fill(fa, features, neural, 3, 2.f);
    fill(fb, features, neural, 4, 2.f);
    fill(prev, previous, 4, 5, 12.f);
    fill(state, raw, 4, 6, 3.f);
    const float t = 0.375f;
    check(cudaMemcpy(time.data, &t, sizeof(t), cudaMemcpyHostToDevice));
    Inputs in{{a.data, b.data, fa.data, fb.data, prev.data, state.data, time.data}};

    Buffer refFlow(flowBytes), refPack(packedBytes), flow(flowBytes), pack(packedBytes + offset);
    void* outputs[]{pack.data + offset, flow.data};
    // Poison independently so matching unwritten bytes (including HWC8 padding)
    // cannot be mistaken for bitwise equality.
    check(cudaMemsetAsync(refFlow.data, 0xaa, flowBytes, stream));
    check(cudaMemsetAsync(refPack.data, 0xaa, packedBytes, stream));
    check(cudaMemsetAsync(outputs[1], 0x55, flowBytes, stream));
    check(cudaMemsetAsync(outputs[0], 0x55, packedBytes, stream));
    auto* ref = reinterpret_cast<float*>(refFlow.data);
    update_flow<<<(n + 255) / 256, 256, 0, stream>>>(in, ref, h, w, f);
    check(cudaGetLastError());
    pack_stage<<<(pixels + 31) / 32, dim3(32, 8), 0, stream>>>(in, ref, refPack.data, h, w, rgb, 1, f);
    check(cudaGetLastError());
    check(cudaStreamSynchronize(stream));

    // A numerical comparison alone would still pass if dispatch silently
    // stopped using the dense kernels. Capture also tests graph compatibility.
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check(rsb_fusion(1, f, in.p, outputs, h, w, rgb, stream));
    check(cudaStreamEndCapture(stream, &graph));
    size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    if (nodes != (dense ? 1 : 2)) {
        std::fprintf(stderr, "Expected %s dispatch, got %zu graph nodes\n", dense ? "dense" : "general", nodes);
        std::exit(1);
    }
    cudaGraphExec_t executable;
    check(cudaGraphInstantiate(&executable, graph, 0));
    check(cudaGraphLaunch(executable, stream));
    check(cudaStreamSynchronize(stream));
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
    compare("FP32 flow", refFlow.data, outputs[1], flowBytes);
    compare("packed tensor", refPack.data, outputs[0], packedBytes);
}
}  // namespace

int main() {
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Exercise both padded frames and legal plugin shapes with partial rows / tiles.
    run(stream, "dense", true, 384, 128, {4, 2, 4});
    run(stream, "dense", true, 384, 128, {4, 1, 2});
    run(stream, "partial", true, 260, 68, {4, 2, 4});
    run(stream, "partial", true, 130, 66, {4, 1, 2});
    run(stream, "minimum", true, 64, 64, {4, 2, 4});
    run(stream, "maximum width", true, 8192, 64, {4, 1, 2});
    run(stream, "large features", false, 128, 128, {16, 1, 2});
    run(stream, "RGBS", false, 128, 128, {4, 2, 4}, 4);
    run(stream, "float features", false, 128, 128, {4, 1, 2, 0, 0});
    run(stream, "Lite", false, 128, 128, {4, 1, 4});
    run(stream, "first flow", false, 128, 128, {4, 2, 4, 1});
    run(stream, "Scale8 first flow", false, 128, 128, {4, 8, 8, 1, 0});
    run(stream, "sparse", false, 128, 128, {4, 4, 8});
    run(stream, "unaligned HWC8", false, 128, 128, {4, 1, 2}, 2, 2);
    check(cudaStreamDestroy(stream));
    std::puts("PASS: dispatch, graph replay, full FP32 flow and all packed bytes.");
}
