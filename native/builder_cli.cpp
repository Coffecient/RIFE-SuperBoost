// SPDX-License-Identifier: MIT
#include <CLI/CLI.hpp>
#include <iostream>

#include "builder.h"

namespace {
namespace fs = std::filesystem;
using rsb::BuilderOptions;

CLI::Option* add_path(CLI::App& app, const char* name, fs::path& path, const char* description) {
    // Resolve UTF-8 arguments before the builder changes directory for ONNX external data.
    auto assign = [name, &path](const std::string& value) {
        if (value.empty())
            throw CLI::ValidationError(name, "Path cannot be empty");
        path = fs::absolute(fs::u8path(value));
    };
    return app.add_option_function<std::string>(name, assign, description)->required()->type_name("PATH");
}

void add_options(CLI::App& app, BuilderOptions& opt) {
    app.add_option("--device", opt.device, "CUDA device ordinal")->required()->check(CLI::Range(0, 255));
    add_path(app, "--runtime-dir", opt.runtime_dir, "NVIDIA DLL directory")->check(CLI::ExistingDirectory);
    // Keep the old paired form (--probe 1) as well as the standalone flag.
    auto* probe = app.add_flag("--probe", opt.probe, "Report device and runtime information without building")
                      ->expected(0, 1)
                      ->check(CLI::IsMember({"1", "true"}))
                      ->multi_option_policy(CLI::MultiOptionPolicy::Throw);

    auto* build = app.add_option_group("Engine build", "Omit these options with --probe.");
    build->excludes(probe);
    add_path(*build, "--onnx", opt.onnx, "Prepared ONNX graph")->check(CLI::ExistingFile);
    add_path(*build, "--engine", opt.engine, "Output engine");
    add_path(*build, "--timing", opt.timing, "Input/output timing cache");
    build->add_option("--width", opt.width, "Padded OPT width")->required()->check(CLI::Range(64, 8192));
    build->add_option("--height", opt.height, "Padded OPT height")->required()->check(CLI::Range(64, 8192));
    const auto bound = CLI::Range(128, 8192);
    build->add_option("--min-width", opt.min_width, "Padded MIN width (supply all four bounds or none)")->check(bound);
    build->add_option("--min-height", opt.min_height, "Padded MIN height")->check(bound);
    build->add_option("--max-width", opt.max_width, "Padded MAX width")->check(bound);
    build->add_option("--max-height", opt.max_height, "Padded MAX height")->check(bound);
    // Check the tokens before integer conversion: CLI11 can convert an empty value to zero.
    build->add_option("--alignment", opt.alignment, "Model alignment")->required()->check(CLI::IsMember({"64", "128"}));
    build->add_option("--channels", opt.channels, "Encoder feature channels")->required()->check(CLI::Range(0, 16));
    build->add_option("--workspace-mib", opt.workspace_mib, "Workspace limit in MiB")
        ->required()
        ->check(CLI::Range(64, 4096));
    build->add_option("--role", opt.role, "Graph role")
        ->required()
        ->check(CLI::IsMember({"full", "encoder", "synthesis"}));

    const auto precision = CLI::IsMember({"fp16", "fp32"});
    build->add_option("--precision", opt.precision, "Neural precision policy")
        ->required()
        ->check(CLI::IsMember({"fp16", "fp32", "coarse012"}));
    build->add_option("--io-precision", opt.io_precision, "RGB storage")->check(precision)->capture_default_str();
    build->add_option("--feature-precision", opt.feature_precision, "Feature storage")
        ->check(precision)
        ->capture_default_str();
}

void validate_options(BuilderOptions& opt) {
    if (opt.probe)
        return;
    if (opt.width % opt.alignment != 0 || opt.height % opt.alignment != 0)
        throw CLI::ValidationError("--width/--height", "Both dimensions must be multiples of --alignment");
    // CLI range checks exclude zero, so it unambiguously means "omitted".
    if (!opt.min_width && !opt.min_height && !opt.max_width && !opt.max_height) {
        opt.min_width = opt.max_width = opt.width;
        opt.min_height = opt.max_height = opt.height;
    } else {
        if (!opt.min_width || !opt.min_height || !opt.max_width || !opt.max_height)
            throw CLI::ValidationError("--min-width/--min-height/--max-width/--max-height", "Supply all four bounds");
        if (opt.alignment != 128)
            throw CLI::ValidationError("--alignment", "Dynamic profiles require 128-pixel alignment");
        if (opt.min_width % opt.alignment || opt.max_width % opt.alignment ||
            opt.min_width > opt.width || opt.width > opt.max_width)
            throw CLI::ValidationError("--min-width/--width/--max-width", "Require aligned MIN <= OPT <= MAX");
        if (opt.min_height % opt.alignment || opt.max_height % opt.alignment ||
            opt.min_height > opt.height || opt.height > opt.max_height)
            throw CLI::ValidationError("--min-height/--height/--max-height", "Require aligned MIN <= OPT <= MAX");
    }
    if (opt.role != "full" && opt.channels != 4 && opt.channels != 16)
        throw CLI::ValidationError("--channels", "Expected 4 or 16 for --role " + opt.role);
    if (opt.precision == "coarse012" && (opt.role != "synthesis" || opt.feature_precision != "fp32"))
        throw CLI::ValidationError("--precision", "coarse012 requires a synthesis graph with FP32 features");
}
}  // namespace

int main(int argc, char** argv) {
    BuilderOptions options;
    CLI::App app{"RIFE-SuperBoost TensorRT builder"};
    try {
        add_options(app, options);
        app.parse(argc, app.ensure_utf8(argv));
        validate_options(options);
        rsb::run_builder(options);
        return 0;
    } catch (const CLI::ParseError& error) {
        return app.exit(error);
    } catch (const std::exception& error) {
        std::cerr << "RIFE-SuperBoost builder: " << error.what() << std::endl;
        return 1;
    }
}
