// SPDX-License-Identifier: MIT
// Optional TensorRT adapter. The same stream and device bindings serve every AOT specialization.
#include <NvInferRuntime.h>
#include <cuda.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <new>

#include "kernel_data.h"
#include "kernel_info.h"
#ifdef RSB_FULL_FUSION
#include "fusion_data.h"
#include "fusion_info.h"
static_assert(fusionSM == targetSM && fusionTile == tile && fusionThreads == threads);
#endif

namespace {
using namespace nvinfer1;

constexpr char pluginVersion[] = "1";
constexpr char pluginNamespace[] = "rife_superboost";

enum class Kind { Dense, Coarse, Stage, Blend };
struct Operation {
    Kind kind;
    const char* name;
    int scale;  // Zero for creators that accept more than one target scale.
    int inputs;
    int outputs;
    int channels;

    int fieldCount() const noexcept {
        return kind == Kind::Dense || (kind == Kind::Coarse && !scale) ? 3 : 1;
    }
    const char* flagName() const noexcept { return kind == Kind::Dense ? "planar" : "first"; }
    DataType resultType() const noexcept {
        return kind == Kind::Dense || kind == Kind::Blend ? DataType::kHALF : DataType::kFLOAT;
    }
};

bool checkCuda(CUresult status) noexcept {
    if (status == CUDA_SUCCESS)
        return true;
    const char* error = nullptr;
    cuGetErrorString(status, &error);
    std::fprintf(stderr, "RSB Triton: CUDA driver error %d (%s)\n", int(status), error ? error : "unknown");
    return false;
}

bool shape(const Dims& d, int channels, int64_t h, int64_t w) noexcept {
    return d.nbDims == 4 && d.d[0] == 1 && d.d[1] == channels && d.d[2] == h && d.d[3] == w;
}

class Kernel {
    // Each execution context gets its own clone. Never serialize CUDA handles or
    // borrow a module from a builder instance that can die before graph replay.
    CUcontext owner = nullptr;
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    unsigned shared = 0;

public:
    Kernel() = default;
    Kernel(const Kernel&) = delete;
    Kernel& operator=(const Kernel&) = delete;

    bool load(const void* cubin, const char* symbol, unsigned sharedBytesRequired) noexcept {
        CUcontext current = nullptr;
        if (!checkCuda(cuCtxGetCurrent(&current)) || !current)
            return false;
        if (module)
            return current == owner;
        CUdevice device;
        int major, minor;
        if (!checkCuda(cuCtxGetDevice(&device)) ||
            !checkCuda(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device)) ||
            !checkCuda(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device)))
            return false;
        if (major * 10 + minor != targetSM) {
            std::fprintf(stderr, "RSB Triton: expected SM %d, got %d.%d; rebuild the CUBINs and DLL\n",
                         targetSM, major, minor);
            return false;
        }
        CUmodule candidate;
        if (!checkCuda(cuModuleLoadData(&candidate, cubin)))
            return false;
        CUfunction kernel;
        if (!checkCuda(cuModuleGetFunction(&kernel, candidate, symbol)) || !checkCuda(cuFuncLoad(kernel))) {
            cuModuleUnload(candidate);
            return false;
        }
        owner = current;
        module = candidate;
        function = kernel;
        shared = sharedBytesRequired;
        return true;
    }

    template<typename... Pointers>
    bool launch(cudaStream_t stream, int h, int w, int scale, Pointers... ptr) const noexcept {
        // The pinned Triton ABI appends two unused scratch pointers.
        void* scratch = nullptr;
        void* params[]{&ptr..., &h, &w, &scratch, &scratch};
        return function && checkCuda(cuLaunchKernel(function, (w / scale + tile - 1) / tile, h / scale, 1,
                                                    threads, 1, 1, shared, stream, params, nullptr));
    }

    ~Kernel() {
        if (module && cuCtxPushCurrent(owner) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

class Warp final : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
    const Operation op;
    const int32_t scale;
    const int32_t planar;
    const int32_t previous;
    const int32_t first;
    const PluginField fields[3]{{"scale", &scale, PluginFieldType::kINT32, 1},
                                {op.flagName(), op.kind == Kind::Dense ? &planar : &first, PluginFieldType::kINT32, 1},
                                {"prev_scale", &previous, PluginFieldType::kINT32, 1}};
    const PluginFieldCollection serialized{op.fieldCount(), fields};
    Kernel update, pack;

    bool load() noexcept {
#ifdef RSB_FULL_FUSION
        if (op.kind == Kind::Stage) {
            if (scale == 32)
                return pack.load(stage32, "stage", stage32Shared);
            if (scale == 16)
                return pack.load(stage16, "stage", stage16Shared);
            return pack.load(stage8, "stage", stage8Shared);
        }
        if (op.kind == Kind::Blend)
            return pack.load(blend1, "blend", blend1Shared);
        if (op.kind == Kind::Coarse) {
            if (previous == 32)
                return update.load(flow32first, "update_flow", flow32firstShared) &&
                       pack.load(coarse32to16, "coarse", coarse32to16Shared);
            if (previous == 16)
                return update.load(first ? flow16first : flow16next, "update_flow",
                                   first ? flow16firstShared : flow16nextShared) &&
                       pack.load(coarse16to8, "coarse", coarse16to8Shared);
            if (scale == 8)
                return update.load(flow8, "update_flow", flow8Shared) && pack.load(coarse8, "coarse", coarse8Shared);
            return update.load(flow4, "update_flow", flow4Shared) && pack.load(coarse4, "coarse", coarse4Shared);
        }
        if (scale == 4)
            return update.load(flow4, "update_flow", flow4Shared) && pack.load(dense8to4, "dense", dense8to4Shared);
        if (previous == 4 && scale == 1)
            return pack.load(dense4to1, "dense", dense4to1Shared);
#endif
        const auto* cubin = planar ? (scale == 1 ? planar1 : planar2) : (scale == 1 ? dense1 : dense2);
        return pack.load(cubin, "dense", planar ? planarSharedBytes[scale] : sharedBytes[scale]);
    }

    bool validInputs(const PluginTensorDesc* in, int64_t h, int64_t w) const noexcept {
        if (!shape(in[0].dims, 3, h, w) || !shape(in[1].dims, 3, h, w))
            return false;
        if (op.kind == Kind::Blend)
            return shape(in[2].dims, 4, h, w) && shape(in[3].dims, 5, h, w);
        if (!shape(in[2].dims, 4, h, w) || !shape(in[3].dims, 4, h, w))
            return false;
        if (op.kind == Kind::Stage)
            return shape(in[4].dims, 1, 1, 1);
        return (first ? shape(in[4].dims, 1, 1, 1) : shape(in[4].dims, 4, h, w)) &&
               shape(in[5].dims, 13, h / previous, w / previous) && shape(in[6].dims, 1, 1, 1);
    }

public:
    Warp(Operation operation, int32_t scaleValue, int32_t planarValue, int32_t previousValue, int32_t firstValue) noexcept
        : op(operation), scale(scaleValue), planar(planarValue), previous(previousValue), first(firstValue) {}

    IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
        switch (type) {
            case PluginCapabilityType::kCORE:
                return static_cast<IPluginV3OneCore*>(this);
            case PluginCapabilityType::kBUILD:
                return static_cast<IPluginV3OneBuild*>(this);
            case PluginCapabilityType::kRUNTIME:
                return static_cast<IPluginV3OneRuntime*>(this);
            default:
                return nullptr;
        }
    }

    IPluginV3* clone() noexcept override { return new (std::nothrow) Warp(op, scale, planar, previous, first); }
    IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
    const char* getPluginName() const noexcept override { return op.name; }
    const char* getPluginVersion() const noexcept override { return pluginVersion; }
    const char* getPluginNamespace() const noexcept override { return pluginNamespace; }
    const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &serialized; }
    int32_t getNbOutputs() const noexcept override { return op.outputs; }

    const char* getMetadataString() noexcept override {
        if (op.kind != Kind::Dense)
            return op.name;
        if (scale == 4)
            return "Triton AOT 8->4 HWC8";
        if (scale == 1 && previous == 4)
            return "Triton AOT 4->1 HWC8";
        if (!planar)
            return scale == 1 ? "Triton AOT 2->1 HWC8" : "Triton AOT 4->2 HWC8";
        return scale == 1 ? "Triton AOT 2->1 NCHW" : "Triton AOT 4->2 NCHW";
    }

    int32_t getOutputDataTypes(DataType* out, int32_t no, const DataType*, int32_t ni) const noexcept override {
        if (!out || no != op.outputs || ni != op.inputs)
            return -1;
        out[0] = op.resultType();
        if (no == 2)
            out[1] = DataType::kFLOAT;
        return 0;
    }

    int32_t getOutputShapes(const DimsExprs* in, int32_t ni, const DimsExprs*, int32_t ns, DimsExprs* out,
                            int32_t no, IExprBuilder& builder) noexcept override {
        if (!in || !out || ni != op.inputs || no != op.outputs || ns != 0 || in[0].nbDims != 4)
            return -1;
        out[0] = in[0];
        // TRT keeps logical NCHW dimensions. kHWC8 pads 28 to 32 physical half lanes per pixel.
        out[0].d[1] = builder.constant(op.channels);
        if (scale > 1) {
            const auto* divisor = builder.constant(scale);
            if (!divisor)
                return -1;
            for (int axis = 2; axis < 4; ++axis)
                out[0].d[axis] = builder.operation(DimensionOperation::kFLOOR_DIV, *in[0].d[axis], *divisor);
        }
        if (no == 2) {
            // The initial coarse update has no incoming flow. Its placeholder is scalar.
            out[1] = in[0];
            out[1].d[1] = builder.constant(4);
            if (!out[1].d[1])
                return -1;
        }
        return out[0].d[1] && out[0].d[2] && out[0].d[3] ? 0 : -1;
    }

    bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* desc, int32_t ni,
                                   int32_t no) noexcept override {
        if (!desc || ni != op.inputs || no != op.outputs || pos < 0 || pos >= ni + no)
            return false;
        const int halfInputs = op.kind == Kind::Dense ? 4 : 2;
        const auto type = pos == ni ? op.resultType() : (pos < halfInputs ? DataType::kHALF : DataType::kFLOAT);
        const bool hwc8 = op.kind == Kind::Dense && pos == ni && !planar;
        const auto format = hwc8 ? TensorFormat::kHWC8 : TensorFormat::kLINEAR;
        return desc[pos].desc.type == type && desc[pos].desc.format == format;
    }

    int32_t configurePlugin(const DynamicPluginTensorDesc*, int32_t ni, const DynamicPluginTensorDesc*,
                            int32_t no) noexcept override {
        return ni == op.inputs && no == op.outputs ? 0 : -1;
    }

    int32_t onShapeChange(const PluginTensorDesc* in, int32_t ni, const PluginTensorDesc* out,
                          int32_t no) noexcept override {
        if (!in || !out || ni != op.inputs || no != op.outputs || in[0].dims.nbDims != 4)
            return -1;
        const auto h = in[0].dims.d[2], w = in[0].dims.d[3];
        const int alignment = previous;
        if (h < 2 || w < 2 || h > 8192 || w > 8192 || h % alignment || w % alignment ||
            !validInputs(in, h, w) || !shape(out[0].dims, op.channels, h / scale, w / scale) ||
            (no == 2 && !shape(out[1].dims, 4, h, w)))
            return -1;
        // Resolve lazy CUDA functions before the stream is captured.
        return load() ? 0 : -1;
    }

    int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* inputs,
                    void* const* outputs, void*, cudaStream_t stream) noexcept override {
        if (!in || !inputs || !outputs)
            return -1;
        for (int i = 0; i < op.inputs + op.outputs; ++i) {
            const void* address = i < op.inputs ? inputs[i] : outputs[i - op.inputs];
            if (!address || reinterpret_cast<uintptr_t>(address) % 16)
                return -1;
        }
        int h = static_cast<int>(in[0].dims.d[2]), w = static_cast<int>(in[0].dims.d[3]);
        const auto* p = inputs;
        if (op.kind == Kind::Blend)
            return pack.launch(stream, h, w, scale, p[0], p[1], p[2], p[3], outputs[0]) ? 0 : -1;
        if (op.kind == Kind::Stage)
            return pack.launch(stream, h, w, scale, p[0], p[1], p[2], p[3], p[4], outputs[0]) ? 0 : -1;
        // Sparse 8->4 refinement must update the entire flow for 4->1,
        // not only the four pixels that feed each downsampled output.
        if (op.kind == Kind::Coarse || scale == 4) {
            if (!update.launch(stream, h, w, 1, p[4], p[5], outputs[1]))
                return -1;
        }
        if (op.kind == Kind::Coarse) {
            return pack.launch(stream, h, w, scale, p[0], p[1], p[2], p[3], outputs[1],
                               p[5], p[6], outputs[0]) ? 0 : -1;
        }
        return pack.launch(stream, h, w, scale, p[0], p[1], p[2], p[3], p[4], p[5], p[6],
                           outputs[0], outputs[1]) ? 0 : -1;
    }
};

class Creator final : public IPluginCreatorV3One {
    const Operation op;
    const PluginField fields[3]{{"scale", nullptr, PluginFieldType::kINT32, 1},
                                {op.flagName(), nullptr, PluginFieldType::kINT32, 1},
                                {"prev_scale", nullptr, PluginFieldType::kINT32, 1}};
    const PluginFieldCollection declared{op.fieldCount(), fields};

public:
    explicit Creator(Operation operation) noexcept : op(operation) {}
    const char* getPluginName() const noexcept override { return op.name; }
    const char* getPluginVersion() const noexcept override { return pluginVersion; }
    const char* getPluginNamespace() const noexcept override { return pluginNamespace; }
    const PluginFieldCollection* getFieldNames() noexcept override { return &declared; }

    IPluginV3* createPlugin(const char*, const PluginFieldCollection* attrs, TensorRTPhase) noexcept override {
        if (!attrs || !attrs->fields)
            return nullptr;
        // Existing 4->2 and 2->1 graphs and plans omit prev_scale.
        const bool legacyDense = op.kind == Kind::Dense && attrs->nbFields == 2;
        if (!legacyDense && attrs->nbFields != op.fieldCount())
            return nullptr;
        int32_t scale = 0, previous = 0, flag = -1;
        for (int i = 0; i < attrs->nbFields; ++i) {
            const auto& field = attrs->fields[i];
            if (!field.name || !field.data || field.length != 1 || field.type != PluginFieldType::kINT32)
                return nullptr;
            const auto value = *static_cast<const int32_t*>(field.data);
            if (std::strcmp(field.name, "scale") == 0)
                scale = value;
            else if (std::strcmp(field.name, op.flagName()) == 0)
                flag = value;
            else if (std::strcmp(field.name, "prev_scale") == 0)
                previous = value;
            else
                return nullptr;
        }
        if (op.fieldCount() == 3 && flag != 0 && flag != 1)
            return nullptr;
        int32_t planar = 0, first = 0;
        if (op.kind == Kind::Dense) {
            planar = flag;
            if (legacyDense && (scale == 1 || scale == 2))
                previous = 2 * scale;
            bool valid = (previous == 2 && scale == 1) || (previous == 4 && scale == 2);
#ifdef RSB_FULL_FUSION
            valid |= !planar && ((previous == 8 && scale == 4) || (previous == 4 && scale == 1));
#endif
            if (!valid)
                return nullptr;
        } else if (op.kind == Kind::Coarse && !op.scale) {
            first = flag;
            if (!((previous == 16 && scale == 8) || (previous == 32 && scale == 16 && first)))
                return nullptr;
        } else if (op.kind == Kind::Stage) {
            if (scale != 8 && scale != 16 && scale != 32)
                return nullptr;
            previous = scale;
        } else {
            if (scale != op.scale)
                return nullptr;
            previous = op.kind == Kind::Coarse ? 8 : 1;
            first = op.kind == Kind::Coarse && scale == 8;
        }
        return new (std::nothrow) Warp(op, scale, planar, previous, first);
    }
};
}  // namespace

// Invoke before ORT first enumerates TensorRT plugins. Keep this DLL loaded
// for the lifetime of the registry, including deserialization of cached plans.
extern "C" __declspec(dllexport) int rsb_register_trt_warp() noexcept {
    static Creator creators[]{
        Creator({Kind::Dense, "FlowWarpPack", 0, 7, 2, 28}),
#ifdef RSB_FULL_FUSION
        Creator({Kind::Coarse, "CoarseWarp88", 8, 7, 2, 28}),
        Creator({Kind::Coarse, "CoarseWarp84", 4, 7, 2, 28}),
        Creator({Kind::Coarse, "CoarseWarp", 0, 7, 2, 28}),
        Creator({Kind::Stage, "StagePack", 0, 5, 1, 15}),
        Creator({Kind::Blend, "WarpBlend", 1, 4, 1, 3}),
#endif
    };
    static const bool registered = [] {
        auto* registry = getPluginRegistry();
        if (!registry)
            return false;
        for (auto& creator : creators) {
            if (!registry->registerCreator(creator, pluginNamespace))
                return false;
        }
        return true;
    }();
    return registered ? 1 : 0;
}
