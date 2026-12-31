// SPDX-License-Identifier: MIT
// Windows x64; the runtime and the Vulkan device must both use CUDA device 0.
#pragma once
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#define VS_USE_API_43
#include <Windows.h>
#include <VSVulkan4.h>
#include <cuda.h>

#include <algorithm>
#include <cstring>
#include <list>
#include <map>
#include <stdexcept>
#include <string>

namespace rsb {

inline void check(CUresult status, const char* op) {
    if (status != CUDA_SUCCESS) {
        const char* why = nullptr;
        cuGetErrorName(status, &why);
        throw std::runtime_error(std::string(op) + ": " + (why ? why : "unknown CUDA error"));
    }
}

struct Current {
    explicit Current(CUcontext context) { check(cuCtxPushCurrent(context), "cuCtxPushCurrent"); }
    ~Current() {
        CUcontext previous;
        cuCtxPopCurrent(&previous);
    }
};

// R83 exports a fresh, caller-owned NT handle even on cache hits.
struct Handle {
    HANDLE value;
    ~Handle() { CloseHandle(value); }
};

struct Mapping {
    const VSVULKANAPI* vk;
    uint64_t id;
    VSGPUMemoryReservation* reservation = nullptr;
    CUexternalMemory memory = nullptr;
    CUdeviceptr base = 0;

    Mapping(const VSVULKANAPI* api, uint64_t key) : vk(api), id(key) {}
    ~Mapping() {
        if (base)
            cuMemFree(base);
        if (memory)
            cuDestroyExternalMemory(memory);
        if (reservation)
            vk->releaseGPUMemoryReservation(reservation);
    }
};

// fmParallelRequests serializes the ready callbacks. One submission stream therefore
// orders both the monotonic completion values and all accesses to the mapping cache.
struct Interop {
    VSCore* core;
    const VSVULKANAPI* vk;
    CUdevice device{};
    CUcontext context = nullptr;
    CUstream stream = nullptr;
    VSGPUTimeline* timeline = nullptr;
    CUexternalSemaphore finished = nullptr;
    uint64_t value = 0;
    std::list<Mapping> mappings;
    std::map<VkSemaphore, CUexternalSemaphore> semaphores;

    Interop(VSCore* c, const VSAPI* api) : core(c), vk(api->getVulkanAPI()) {}
    Interop(const Interop&) = delete;
    Interop& operator=(const Interop&) = delete;

    void init() {
        char error[512]{};
        VSVulkanCoreInfo info{};
        if (vk->getVulkanCoreInfo(core, &info, error, sizeof(error)))
            throw std::runtime_error(error);
        if (info.exportHandleType != VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT ||
            info.semaphoreExportHandleType != VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT)
            throw std::runtime_error("RSB: Vulkan Win32 memory and timeline export required");

        check(cuInit(0), "cuInit");
        check(cuDeviceGet(&device, 0), "cuDeviceGet");
        CUuuid uuid{};
        check(cuDeviceGetUuid(&uuid, device), "cuDeviceGetUuid");
        if (std::memcmp(uuid.bytes, info.deviceUUID, VK_UUID_SIZE))
            throw std::runtime_error("RSB: select the Vulkan device matching CUDA:0 before creating GPU nodes");
        check(cuDevicePrimaryCtxRetain(&context, device), "cuDevicePrimaryCtxRetain");
        Current guard(context);
        check(cuStreamCreate(&stream, CU_STREAM_NON_BLOCKING), "cuStreamCreate");
        timeline = vk->createGPUTimeline(core, error, sizeof(error));
        if (!timeline)
            throw std::runtime_error(error);
        finished = importSemaphore(vk->getGPUTimelineSemaphore(timeline));
    }

    ~Interop() {
        if (context) {
            if (cuCtxPushCurrent(context) == CUDA_SUCCESS) {
                if (stream)
                    cuStreamSynchronize(stream);
                mappings.clear();
                for (auto& entry : semaphores)
                    if (entry.second)
                        cuDestroyExternalSemaphore(entry.second);
                if (stream)
                    cuStreamDestroy(stream);
                CUcontext previous;
                cuCtxPopCurrent(&previous);
            }
            cuDevicePrimaryCtxRelease(device);
        }
        if (timeline)
            vk->freeGPUTimeline(timeline);
    }

    CUdeviceptr map(const VSFrame* frame, int plane) {
        char error[512]{};
        VSVulkanExportedMemory exported{};
        if (vk->exportGPUPlane(frame, plane, &exported, error, sizeof(error)))
            throw std::runtime_error(error);
        Handle handle{reinterpret_cast<HANDLE>(exported.handle)};
        auto found = std::find_if(mappings.begin(), mappings.end(),
                                  [&](const auto& m) { return m.id == exported.memoryId; });
        if (found != mappings.end()) {
            mappings.splice(mappings.begin(), mappings, found);
        } else {
            // Nine planes at most in the current call. An LRU victim cannot be one
            // of those, but an older submission can still be reading its memory.
            if (mappings.size() == 12) {
                check(cuStreamSynchronize(stream), "CUDA mapping eviction");
                mappings.pop_back();
            }
            auto& m = mappings.emplace_front(vk, exported.memoryId);
            try {
                // Windows charges each imported allocator block against the budget again.
                m.reservation = vk->reserveGPUMemory(core, exported.memorySize, error, sizeof(error));
                if (!m.reservation)
                    throw std::runtime_error(error);
                CUDA_EXTERNAL_MEMORY_HANDLE_DESC desc{};
                desc.type = CU_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32;
                desc.handle.win32.handle = handle.value;
                desc.size = exported.memorySize;
                check(cuImportExternalMemory(&m.memory, &desc), "cuImportExternalMemory");
                CUDA_EXTERNAL_MEMORY_BUFFER_DESC buffer{};
                buffer.size = exported.memorySize;
                check(cuExternalMemoryGetMappedBuffer(&m.base, m.memory, &buffer), "cuExternalMemoryGetMappedBuffer");
            } catch (...) {
                mappings.pop_front();
                throw;
            }
        }
        return mappings.front().base + exported.offset;
    }

    // Inputs returned by getExportableFrameFilter always use core-owned timelines.
    CUexternalSemaphore importSemaphore(VkSemaphore sem) {
        auto& imported = semaphores[sem];
        if (!imported) {
            VSVulkanExportedSemaphore exported{};
            char error[512]{};
            if (vk->exportGPUSemaphore(core, sem, &exported, error, sizeof(error)))
                throw std::runtime_error(error);
            Handle handle{reinterpret_cast<HANDLE>(exported.handle)};
            CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC desc{};
            desc.type = CU_EXTERNAL_SEMAPHORE_HANDLE_TYPE_TIMELINE_SEMAPHORE_WIN32;
            desc.handle.win32.handle = handle.value;
            check(cuImportExternalSemaphore(&imported, &desc), "cuImportExternalSemaphore");
        }
        return imported;
    }

    void wait(VkSemaphore sem, uint64_t ready) {
        auto imported = importSemaphore(sem);
        CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS params{};
        params.params.fence.value = ready;
        check(cuWaitExternalSemaphoresAsync(&imported, &params, 1, stream), "cuWaitExternalSemaphoresAsync");
    }

    void publish(const VSFrame* left, const VSFrame* right, VSFrame* output) {
        CUDA_EXTERNAL_SEMAPHORE_SIGNAL_PARAMS params{};
        params.params.fence.value = value + 1;
        check(cuSignalExternalSemaphoresAsync(&finished, &params, 1, stream), "cuSignalExternalSemaphoresAsync");
        ++value;
        // Signal is already in flight. On borrowed inputs this records the last
        // reader without replacing the shared hand-over pair seen by other taps.
        for (int p = 0; p < 3; ++p) {
            vk->setGPUPlaneProducer(left, p, timeline, value);
            vk->setGPUPlaneProducer(right, p, timeline, value);
            vk->setGPUPlaneProducer(output, p, timeline, value);
        }
    }
};

}  // namespace rsb
