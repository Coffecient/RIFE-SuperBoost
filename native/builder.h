// SPDX-License-Identifier: MIT
#pragma once

#include <filesystem>
#include <string>

namespace rsb {
struct BuilderOptions {
    int device{};
    std::filesystem::path runtime_dir;
    bool probe{};

    std::filesystem::path onnx;
    std::filesystem::path engine;
    std::filesystem::path timing;
    // Padded profile dimensions. The CLI expands a lone width/height to MIN = OPT = MAX.
    int width{};
    int height{};
    int min_width{};
    int min_height{};
    int max_width{};
    int max_height{};
    int alignment{};
    int channels{};
    int workspace_mib{};
    std::string role;
    std::string precision;
    std::string io_precision{"fp32"};
    std::string feature_precision{"fp32"};
};

void run_builder(const BuilderOptions& options);
}  // namespace rsb
