// SPDX-License-Identifier: MIT
// TensorRT-independent ORT CUDA custom op. The AOT binaries are part of this DLL.
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#include <cuda.h>
#include <mutex>
#include "kernel_info.h"
#include "kernel_data.h"

namespace {
constexpr auto halfType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16;
constexpr auto floatType = ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT;

void check(CUresult code) {
    if (code == CUDA_SUCCESS) return;
    const char* error = nullptr;
    cuGetErrorString(code, &error);
    throw std::runtime_error(error ? error : "CUDA driver error in FlowWarpPack");
}

struct WarpKernel {
    const int scale;
    const bool planar;
    std::once_flag loaded;
    CUmodule module = nullptr;
    CUfunction function = nullptr;
    CUcontext owner = nullptr;

    WarpKernel(int s, bool p) : scale(s), planar(p) {}
    ~WarpKernel() {
        if (module) cuModuleUnload(module);
    }

    void load(CUcontext current) {
        CUdevice device;
        int major, minor;
        check(cuCtxGetDevice(&device));
        check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, device));
        check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, device));
        if (major * 10 + minor != targetSM)
            throw std::runtime_error("Wrong GPU architecture: rebuild the Triton CUBINs and DLL");
        const unsigned char* data = planar ? (scale == 1 ? planar1 : planar2) : (scale == 1 ? dense1 : dense2);
        CUmodule candidate;
        check(cuModuleLoadData(&candidate, data));
        auto status = cuModuleGetFunction(&function, candidate, "dense");
        if (status != CUDA_SUCCESS) {
            cuModuleUnload(candidate);
            check(status);
        }
        owner = current;
        module = candidate;
    }

    OrtStatusPtr ComputeV2(OrtKernelContext* context) noexcept {
        try {
            Ort::KernelContext ctx(context);
            auto shape = ctx.GetInput(0).GetTensorTypeAndShapeInfo().GetShape();
            const int prev = 2 * scale;
            if (shape.size() != 4 || shape[2] < prev || shape[3] < prev || shape[2] > 8192 ||
                shape[3] > 8192 || shape[2] % prev || shape[3] % prev)
                throw std::invalid_argument("FlowWarpPack requires aligned H,W <= 8192");
            int h = static_cast<int>(shape[2]), w = static_cast<int>(shape[3]);
            const int64_t expected[7][4] = {
                {1,3,h,w}, {1,3,h,w}, {1,4,h,w}, {1,4,h,w}, {1,4,h,w},
                {1,13,h/prev,w/prev}, {1,1,1,1}
            };
            const void* ptr[9];
            for (int i = 0; i < 7; ++i) {
                auto input = ctx.GetInput(i);
                auto actual = input.GetTensorTypeAndShapeInfo().GetShape();
                if (actual.size() != 4 || !std::equal(actual.begin(), actual.end(), expected[i]))
                    throw std::invalid_argument("Wrong FlowWarpPack input shape at " + std::to_string(i));
                ptr[i] = input.GetTensorRawData();
            }
            const int64_t nchw[] = {1,28,h/scale,w/scale};
            const int64_t nhwc[] = {1,h/scale,w/scale,32};
            ptr[7] = ctx.GetOutput(0, planar ? nchw : nhwc, 4).GetTensorMutableRawData();
            ptr[8] = ctx.GetOutput(1, expected[4], 4).GetTensorMutableRawData();
            for (auto addr : ptr) {
                if (!addr || reinterpret_cast<uintptr_t>(addr) % 16)
                    throw std::invalid_argument("Triton AOT requires 16-byte aligned device pointers");
            }

            CUcontext current;
            check(cuCtxGetCurrent(&current));
            std::call_once(loaded, [&] { load(current); });
            if (owner != current) throw std::runtime_error("CUDA context changed within one ORT kernel");
            auto stream = static_cast<CUstream>(ctx.GetGPUComputeStream());
            // The pinned ABI appends two unused scratch pointers, checked at compile time.
            void* scratch = nullptr;
            void* params[]{&ptr[0], &ptr[1], &ptr[2], &ptr[3], &ptr[4], &ptr[5], &ptr[6],
                           &ptr[7], &ptr[8], &h, &w, &scratch, &scratch};
            unsigned shared = planar ? planarSharedBytes[scale] : sharedBytes[scale];
            check(cuLaunchKernel(function, (w / scale + tile - 1) / tile, h / scale, 1,
                                 threads, 1, 1, shared, stream, params, nullptr));
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::Status(e).release();
        }
    }
};

struct WarpOp : Ort::CustomOpBase<WarpOp, WarpKernel, true> {
    const char* GetName() const { return "FlowWarpPack"; }
    const char* GetExecutionProviderType() const { return "CUDAExecutionProvider"; }
    size_t GetInputTypeCount() const { return 7; }
    size_t GetOutputTypeCount() const { return 2; }
    ONNXTensorElementDataType GetInputType(size_t i) const { return i < 4 ? halfType : floatType; }
    ONNXTensorElementDataType GetOutputType(size_t i) const { return i == 0 ? halfType : floatType; }

    OrtStatusPtr CreateKernelV2(const OrtApi&, const OrtKernelInfo* info, void** kernel) const noexcept {
        try {
            Ort::ConstKernelInfo attrs(info);
            auto scale = attrs.GetAttribute<int64_t>("scale");
            auto planar = attrs.GetAttribute<int64_t>("planar");
            if ((scale != 1 && scale != 2) || (planar != 0 && planar != 1))
                throw std::invalid_argument("Invalid FlowWarpPack attributes");
            *kernel = new WarpKernel(static_cast<int>(scale), planar != 0);
            return nullptr;
        } catch (const std::exception& e) {
            return Ort::Status(e).release();
        }
    }

    static OrtStatusPtr InferOutputShape(Ort::ShapeInferContext& ctx) noexcept {
        try {
            auto scale = ctx.GetAttrInt("scale");
            auto planar = ctx.GetAttrInt("planar");
            const auto& rgb = ctx.GetInputShape(0);
            if (rgb.size() != 4 || (scale != 1 && scale != 2))
                throw std::invalid_argument("Invalid FlowWarpPack scale or rank");
            using Dim = Ort::ShapeInferContext::SymbolicInteger;
            auto reduced = [scale](Dim dim, const char* symbol) -> Dim {
                if (scale == 1) return dim;
                return dim.IsInt() ? Dim(dim.AsInt() / scale) : Dim(symbol);
            };
            Dim h = reduced(rgb[2], "height_half"), w = reduced(rgb[3], "width_half");
            using Shape = Ort::ShapeInferContext::Shape;
            auto status = ctx.SetOutputShape(0, planar ? Shape{1,28,h,w} : Shape{1,h,w,32}, halfType);
            if (!status.IsOK()) return status.release();
            return ctx.SetOutputShape(1, {1,4,rgb[2],rgb[3]}, floatType).release();
        } catch (const std::exception& e) {
            return Ort::Status(e).release();
        }
    }
};
}  // namespace

extern "C" __declspec(dllexport) OrtStatusPtr ORT_API_CALL
RegisterCustomOps(OrtSessionOptions* options, const OrtApiBase* base) {
    static std::once_flag init;
    std::call_once(init, [base] { Ort::InitApi(base->GetApi(ORT_API_VERSION)); });
    try {
        static WarpOp op;
        static Ort::CustomOpDomain domain = [] {
            Ort::CustomOpDomain result("rsb.triton");
            result.Add(&op);
            return result;
        }();
        return Ort::GetApi().AddCustomOpDomain(options, domain);
    } catch (const std::exception& e) {
        return Ort::Status(e).release();
    }
}
