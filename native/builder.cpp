// SPDX-License-Identifier: MIT
#include "builder.h"

#include <NvOnnxParser.h>

#include <chrono>
#include <iostream>
#include <map>

#include "common.h"
#include "fusion.h"
using namespace rsb;

namespace {
class BuildMonitor final : public nvinfer1::IProgressMonitor {
    std::mutex mutex;
    std::map<std::string, int> totals;
    std::chrono::steady_clock::time_point last{};

public:
    void phaseStart(const char* name, const char*, int32_t steps) noexcept override {
        // name/steps: TensorRT's real phase-local progress, not an overall ETA.
        try {
            std::lock_guard<std::mutex> guard(mutex);
            totals[name] = steps;
        } catch (...) {
        }
    }

    bool stepComplete(const char* name, int32_t step) noexcept override {
        // name/step: Completed work in the current optimizer phase.
        try {
            std::lock_guard<std::mutex> guard(mutex);
            auto now = std::chrono::steady_clock::now();
            if (now - last >= std::chrono::seconds(1)) {
                std::cerr << "TensorRT phase: " << name << " | " << step << '/' << totals[name] << std::endl;
                last = now;
            }
        } catch (...) {
        }
        return true;
    }

    void phaseFinish(const char* name) noexcept override {
        // name: Finished phase; its counter is no longer active.
        try {
            std::lock_guard<std::mutex> guard(mutex);
            totals.erase(name);
        } catch (...) {
        }
    }
};

void validate_runtime(const fs::path& runtime_dir) {
    require(getInferLibVersion() == NV_TENSORRT_VERSION, "Builder TensorRT runtime/SDK mismatch");
    require(getInferLibBuildVersion() == TRT_BUILD_ENTERPRISE, "Builder TensorRT build-number mismatch");
    for (auto name : {"nvinfer_10.dll", "nvonnxparser_10.dll"})
        require(fs::equivalent(module_path(name), runtime_dir / name), "Builder loaded an unexpected NVIDIA DLL");
}

nvinfer1::DataType data_type(const std::string& precision) {
    return precision == "fp16" ? nvinfer1::DataType::kHALF : nvinfer1::DataType::kFLOAT;
}

void build_engine(const BuilderOptions& opt) {
    Logger logger;
    require(rsb_register_fusions(), "Cannot register the prepared TensorRT fusion operators");

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(logger));
    require(bool(builder), "Builder creation failed");
    const uint32_t flags = 1U << uint32_t(nvinfer1::NetworkDefinitionCreationFlag::kSTRONGLY_TYPED);
    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(flags));
    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, logger));

    auto onnx = read_file(opt.onnx);
    // Resolve external data beside the prepared graph. All output paths are already absolute.
    fs::current_path(opt.onnx.parent_path());
    std::cerr << "Parsing prepared ONNX: " << opt.onnx.u8string() << std::endl;
    auto graph_name = opt.onnx.filename().u8string();
    require(parser->parse(onnx.data(), onnx.size(), graph_name.c_str()), "ONNX parse failed: " + logger.last);

    const bool coarse = opt.precision == "coarse012";
    // Each prepared IFBlock has two stem, eight residual and one head convolution.
    constexpr int convs_per_block = 11;
    int neural_layers = 0, sampling_layers = 0, fusion_layers = 0;
    for (int i = 0; i < network->getNbLayers(); ++i) {
        auto* layer = network->getLayer(i);
        if (layer->getType() == nvinfer1::LayerType::kPLUGIN_V3) {
            if (coarse)
                require(neural_layers == fusion_layers * convs_per_block,
                        "Unexpected coarse012 stage boundary");
            ++fusion_layers;
        }
        if (layer->getType() == nvinfer1::LayerType::kCONVOLUTION ||
            layer->getType() == nvinfer1::LayerType::kDECONVOLUTION) {
            const auto expected = coarse ? (neural_layers < 3 * convs_per_block ? nvinfer1::DataType::kFLOAT
                                                                              : nvinfer1::DataType::kHALF)
                                         : data_type(opt.precision);
            require(layer->getInput(0)->getType() == expected && layer->getOutput(0)->getType() == expected,
                    "Prepared graph neural precision does not match the selected policy");
            ++neural_layers;
        }
        if (layer->getType() == nvinfer1::LayerType::kGRID_SAMPLE) {
            require(layer->getInput(0)->getType() == nvinfer1::DataType::kFLOAT &&
                        layer->getInput(1)->getType() == nvinfer1::DataType::kFLOAT &&
                        layer->getOutput(0)->getType() == nvinfer1::DataType::kFLOAT,
                    "GridSample must retain FP32 source/grid/output");
            ++sampling_layers;
        }
    }
    require(neural_layers > 0, "Prepared graph contains no neural layers");
    if (coarse)
        require(neural_layers == 5 * convs_per_block && fusion_layers == 6,
                "coarse012 requires five fused IFBlocks and a final blend");

    const int inputs = opt.role == "full" ? 3 : opt.role == "encoder" ? 1 : 5;
    require(network->getNbInputs() == inputs && network->getNbOutputs() == 1, "Unexpected prepared graph IO count");

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    BuildMonitor monitor;
    config->setProgressMonitor(&monitor);
    config->clearFlag(nvinfer1::BuilderFlag::kTF32);
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, size_t(opt.workspace_mib) << 20);
    config->setBuilderOptimizationLevel(3);
    config->setMaxAuxStreams(0);

    auto* profile = builder->createOptimizationProfile();
    require(profile, "Optimization profile allocation failed");
    for (int i = 0; i < network->getNbInputs(); ++i) {
        auto* tensor = network->getInput(i);
        std::string name(tensor->getName());
        if (name == "timestep") {
            require(tensor->getType() == nvinfer1::DataType::kFLOAT, "Runtime scalar time must remain FP32");
            continue;
        }
        bool feature = name == "feature0" || name == "feature1";
        const auto& storage = feature ? opt.feature_precision : opt.io_precision;
        require(tensor->getType() == data_type(storage), "Prepared graph input storage differs from the descriptor");
        require((opt.role == "encoder" && name == "image") ||
                    (opt.role != "encoder" && (name == "image0" || name == "image1")) ||
                    (opt.role == "synthesis" && feature),
                "Unexpected graph input name");
        // The two RGB frames and cached features must share the same spatial bounds.
        using Selector = nvinfer1::OptProfileSelector;
        const int channels = feature ? opt.channels : 3;
        const auto set_shape = [&](Selector selector, int width, int height) {
            require(profile->setDimensions(name.c_str(), selector, nvinfer1::Dims4(1, channels, height, width)),
                    "Invalid profile shape for " + name);
        };
        set_shape(Selector::kMIN, opt.min_width, opt.min_height);
        set_shape(Selector::kOPT, opt.width, opt.height);
        set_shape(Selector::kMAX, opt.max_width, opt.max_height);
    }
    require(config->addOptimizationProfile(profile) >= 0, "Profile registration failed");

    std::vector<char> cache_data;
    if (fs::exists(opt.timing))
        cache_data = read_file(opt.timing);
    std::unique_ptr<nvinfer1::ITimingCache> cache(config->createTimingCache(cache_data.data(), cache_data.size()));
    require(cache && config->setTimingCache(*cache, false), "Timing cache rejected");
    std::cerr << "Selecting GPU tactics and compiling the engine" << std::endl;

    std::unique_ptr<nvinfer1::IHostMemory> plan(builder->buildSerializedNetwork(*network, *config));
    require(bool(plan), "Engine build failed: " + logger.last);
    write_file(opt.engine, plan->data(), plan->size());
    std::unique_ptr<nvinfer1::IHostMemory> serialized_cache(cache->serialize());
    require(bool(serialized_cache), "Timing cache serialization failed");
    write_file(opt.timing, serialized_cache->data(), serialized_cache->size());
    std::cout << "{\"status\":\"built\",\"engine_bytes\":" << plan->size() << ",\"precision\":" << quote(opt.precision)
              << ",\"neural_layers\":" << neural_layers << ",\"sampling_layers_fp32\":" << sampling_layers
              << ",\"fusion_layers\":" << fusion_layers << ",\"tf32\":false,\"device\":" << device_json(opt.device)
              << '}' << std::endl;
}
}  // namespace

void rsb::run_builder(const BuilderOptions& options) {
    DeviceScope scope(options.device);
    validate_runtime(options.runtime_dir);
    if (options.probe) {
        std::cout << device_json(options.device) << std::endl;
        return;
    }
    build_engine(options);
}
