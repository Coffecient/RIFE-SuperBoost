// SPDX-License-Identifier: MIT
#include "interop.h"

#include <VSHelper4.h>

#include <memory>
#include <numeric>

namespace {
using Frame = std::unique_ptr<const VSFrame, decltype(VSAPI::freeFrame)>;
using Output = std::unique_ptr<VSFrame, decltype(VSAPI::freeFrame)>;
using Map = std::unique_ptr<VSMap, decltype(VSAPI::freeMap)>;

struct Trace {
    int64_t copies[6]{};
    int64_t values[6]{};
    int64_t buffers[6]{};

    void write(const VSAPI* api, VSMap* props, int64_t waits, int64_t signal) const {
        api->mapSetInt(props, "_RSBCopiedPlanes", std::accumulate(copies, copies + 6, int64_t{}), maReplace);
        api->mapSetIntArray(props, "_RSBCopyMask", copies, 6);
        api->mapSetIntArray(props, "_RSBHandovers", values, 6);
        api->mapSetIntArray(props, "_RSBBuffers", buffers, 6);
        api->mapSetInt(props, "_RSBWaits", waits, maReplace);
        api->mapSetInt(props, "_RSBSignal", signal, maReplace);
    }
};

struct Bridge {
    const VSAPI* api;
    std::unique_ptr<VSNode, decltype(VSAPI::freeNode)> clip;
    std::unique_ptr<VSFunction, decltype(VSAPI::freeFunction)> callback;
    VSVideoInfo vi;
    bool trace;
    // Destroyed first: drain the stream before dropping the callback or its owners.
    rsb::Interop gpu;

    Bridge(const VSMap* in, VSCore* core, const VSAPI* vs)
        : api(vs),
          clip(api->mapGetNode(in, "clip", 0, nullptr), api->freeNode),
          callback(api->mapGetFunction(in, "callback", 0, nullptr), api->freeFunction),
          vi(*api->getVideoInfo(clip.get())),
          gpu(core, vs) {
        int error{};
        trace = api->mapGetInt(in, "trace", 0, &error) != 0;
    }

    Output original(int index, VSFrameContext* ctx) {
        Frame src(api->getFrameFilter(index, clip.get(), ctx), api->freeFrame);
        // Only frame properties change; the Vulkan planes stay shared.
        return Output(api->copyFrame(src.get(), gpu.core), api->freeFrame);
    }

    VSVulkanPlaneInfo plane(const VSFrame* frame, int p) const {
        VSVulkanPlaneInfo info{};
        if (gpu.vk->getGPUPlane(frame, p, &info))
            throw std::runtime_error("RSB: expected a GPU plane");
        return info;
    }

    Frame input(int index, VSFrameContext* ctx, Trace& stats, int offset, std::map<VkSemaphore, uint64_t>& waits) {
        VkBuffer before[3]{};
        if (trace) {
            Frame src(api->getFrameFilter(index, clip.get(), ctx), api->freeFrame);
            for (int p = 0; p < 3; ++p)
                before[p] = plane(src.get(), p).buffer;
        }  // Release the probe BEFORE hand-over so it does not force a copy.
        char error[512]{};
        Frame src(gpu.vk->getExportableFrameFilter(index, clip.get(), ctx, error, sizeof(error)), api->freeFrame);
        if (!src)
            throw std::runtime_error(error);
        for (int p = 0; p < 3; ++p) {
            auto info = plane(src.get(), p);
            if (info.readySemaphore) {
                auto& latest = waits[info.readySemaphore];
                latest = std::max(latest, info.readyValue);
            }
            if (trace) {
                stats.copies[offset + p] = before[p] != info.buffer;
                stats.values[offset + p] = info.readyValue;
                stats.buffers[offset + p] = reinterpret_cast<int64_t>(info.buffer);
            }
        }
        return src;
    }

    void bind(VSMap* args, const char* name, const VSFrame* frame) {
        int64_t planes[6]{};
        for (int p = 0; p < 3; ++p) {
            planes[2 * p] = static_cast<int64_t>(gpu.map(frame, p));
            planes[2 * p + 1] = api->getStride(frame, p);
        }
        api->mapSetIntArray(args, name, planes, 6);
    }

    Output midpoint(int index, VSFrameContext* ctx) {
        Trace stats;
        std::map<VkSemaphore, uint64_t> waits;
        auto left = input(index, ctx, stats, 0, waits);
        auto right = input(index + 1, ctx, stats, 3, waits);
        Output dst(gpu.vk->newGPUVideoFrame(&vi.format, vi.width, vi.height, left.get(), gpu.core), api->freeFrame);
        if (!dst)
            throw std::runtime_error("RSB: cannot allocate GPU output");
        rsb::Current guard(gpu.context);
        Map args(api->createMap(), api->freeMap);
        Map ret(api->createMap(), api->freeMap);
        api->mapSetInt(args.get(), "n", index, maReplace);
        api->mapSetInt(args.get(), "stream", reinterpret_cast<int64_t>(gpu.stream), maReplace);
        bind(args.get(), "left", left.get());
        bind(args.get(), "right", right.get());
        bind(args.get(), "out", dst.get());
        try {
            for (auto [sem, value] : waits)
                gpu.wait(sem, value);
            api->callFunction(callback.get(), args.get(), ret.get());
            if (auto error = api->mapGetError(ret.get()))
                throw std::runtime_error(error);
            int error{};
            if (api->mapGetInt(ret.get(), "val", 0, &error) != 1 || error)
                throw std::runtime_error("RSB: callback must return 1 after enqueueing the output");
            gpu.publish(left.get(), right.get(), dst.get());
        } catch (...) {
            // No completion pair was published. Drain work enqueued by a failing
            // callback before VS can recycle either input or the discarded output.
            rsb::check(cuStreamSynchronize(gpu.stream), "RSB callback cleanup");
            throw;
        }
        if (trace)
            stats.write(api, api->getFramePropertiesRW(dst.get()), waits.size(), gpu.value);
        return dst;
    }
};

const VSFrame* VS_CC getFrame(int n, int reason, void* data, void**, VSFrameContext* ctx, VSCore*, const VSAPI* api) {
    auto& d = *static_cast<Bridge*>(data);
    const int index = n / 2;
    const bool interpolate = (n % 2) && n + 1 < d.vi.numFrames;
    if (reason == arInitial) {
        api->requestFrameFilter(index, d.clip.get(), ctx);
        if (interpolate)
            api->requestFrameFilter(index + 1, d.clip.get(), ctx);
    } else if (reason == arAllFramesReady) {
        try {
            auto dst = interpolate ? d.midpoint(index, ctx) : d.original(index, ctx);
            auto props = api->getFramePropertiesRW(dst.get());
            int numError{}, denError{};
            auto num = api->mapGetInt(props, "_DurationNum", 0, &numError);
            auto den = api->mapGetInt(props, "_DurationDen", 0, &denError);
            if (!numError && !denError) {
                if (den > INT64_MAX / 2 || den <= 0 || num < 0)
                    throw std::runtime_error("RSB: invalid or overflowing frame duration");
                vsh::muldivRational(&num, &den, 1, 2);
                api->mapSetInt(props, "_DurationNum", num, maReplace);
                api->mapSetInt(props, "_DurationDen", den, maReplace);
            }
            return dst.release();
        } catch (const std::exception& e) {
            api->setFilterError(e.what(), ctx);
        }
    }
    return nullptr;
}

void VS_CC destroy(void* data, VSCore*, const VSAPI*) { delete static_cast<Bridge*>(data); }

void VS_CC create(const VSMap* in, VSMap* out, void*, VSCore* core, const VSAPI* api) {
    try {
        auto d = std::make_unique<Bridge>(in, core, api);
        auto& vi = d->vi;
        if (!vsh::isConstantVideoFormat(&vi) || !vsh::isSameVideoPresetFormat(pfRGBH, &vi.format, core, api))
            throw std::runtime_error("RSB: constant GPU RGBH required");
        if (vi.numFrames > INT_MAX / 2 || vi.fpsNum > INT64_MAX / 2)
            throw std::runtime_error("RSB: doubled length or frame rate overflows");
        vi.numFrames *= 2;
        vsh::muldivRational(&vi.fpsNum, &vi.fpsDen, 2, 1);
        d->gpu.init();
        VSFilterDependency dep{d->clip.get(), rpGeneral};
        api->createVideoFilterEx(out, "RSBInterpolate", &vi, getFrame, destroy, fmParallelRequests, ffGPUOutput, &dep,
                                 1, d.get(), core);
        if (!api->mapGetError(out))
            d.release();
    } catch (const std::exception& e) {
        api->mapSetError(out, e.what());
    }
}
}  // namespace

VS_EXTERNAL_API(void) VapourSynthPluginInit2(VSPlugin* plugin, const VSPLUGINAPI* api) {
    api->configPlugin("org.rifesuperboost.ort.gpu", "rsbgpu", "RSB R83 CUDA bridge", VS_MAKE_VERSION(1, 0),
                      VAPOURSYNTH_API_VERSION, 0, plugin);
    api->registerFunction("Interpolate", "clip:vnode:gpu;callback:func;trace:int:opt;", "clip:vnode:gpu;", create,
                          nullptr, plugin);
}
