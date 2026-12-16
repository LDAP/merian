#include "merian-graph/nodes/denox/denox_compiler.hpp"
#include "merian-graph/nodes/denox/onnx.hpp"

#include "merian/io/file_loader.hpp"
#include "merian/utils/defer.hpp"
#include "merian/utils/stopwatch.hpp"

#include "subprocess/ProcessBuilder.hpp"
#include "subprocess/basic_types.hpp"
#include "subprocess/shell_utils.hpp"

#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include <array>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>

namespace merian {

namespace {

constexpr const char* ENV_EXECUTABLE = "MERIAN_DENOX";
constexpr std::chrono::seconds LOG_INTERVAL{5};

std::filesystem::path cache_directory() {
    const auto from_env = [](const char* name) -> std::filesystem::path {
        const char* value = std::getenv(name);
        return value == nullptr ? "" : value;
    };
#ifdef _WIN32
    std::filesystem::path root = from_env("LOCALAPPDATA");
#else
    std::filesystem::path root = from_env("XDG_CACHE_HOME");
    if (root.empty() && !from_env("HOME").empty()) {
        root = from_env("HOME") / ".cache";
    }
#endif
    if (root.empty()) {
        root = std::filesystem::temp_directory_path();
    }
    return root / "merian" / "denox";
}

uint64_t fnv1a64(const std::string_view bytes, uint64_t hash) {
    for (const char byte : bytes) {
        hash = (hash ^ static_cast<uint8_t>(byte)) * 1099511628211ull;
    }
    return hash;
}

// Runs the command and logs the last line it printed from time to time.
void run(const std::vector<std::string>& command) {
    SPDLOG_DEBUG("running command {}", fmt::join(command, " "));
    subprocess::Popen process = subprocess::RunBuilder(command)
                                    .cout(subprocess::PipeOption::pipe)
                                    .cerr(subprocess::PipeOption::cout)
                                    .popen();
    std::string output;
    std::array<char, 4096> chunk;
    Stopwatch since_log;
    while (true) {
        const auto size = subprocess::pipe_read(process.cout, chunk.data(), chunk.size());
        if (size < 0 && errno == EINTR) {
            continue;
        }
        if (size <= 0) {
            break;
        }
        output.append(chunk.data(), static_cast<std::size_t>(size));
        if (since_log.duration() > LOG_INTERVAL) {
            const std::size_t end = output.find_last_of('\n');
            if (end != std::string::npos && end > 0) {
                const std::size_t begin = output.find_last_of('\n', end - 1);
                const std::size_t start = begin == std::string::npos ? 0 : begin + 1;
                SPDLOG_INFO("denox: {}", std::string_view(output).substr(start, end - start));
                since_log.reset();
            }
        }
    }
    if (process.wait() != 0) {
        constexpr std::size_t MAX_OUTPUT = 2000;
        throw std::runtime_error{fmt::format(
            "denox failed (exit code {}):\n{}\n{}", process.returncode,
            std::string_view(output).substr(output.size() - std::min(output.size(), MAX_OUTPUT)),
            fmt::join(command, " "))};
    }
}

} // namespace

std::string denox_find_executable() {
    if (const char* executable = std::getenv(ENV_EXECUTABLE);
        executable != nullptr && *executable != '\0') {
        return executable;
    }
#ifdef MERIAN_DENOX_EXECUTABLE
    for (const char* executable : {MERIAN_DENOX_EXECUTABLE, MERIAN_DENOX_INSTALLED_EXECUTABLE}) {
        if (std::filesystem::exists(executable)) {
            return executable;
        }
    }
#endif
    return subprocess::find_program("denox");
}

bool config_denox_tuning(Properties& config, DenoxTuning& tuning) {
    int selected = static_cast<int>(tuning);
    if (!config.config_options("tuning", selected, {"quick", "thorough"},
                               Properties::OptionsStyle::COMBO,
                               "how long denox searches for the fastest shaders, once per network "
                               "and device")) {
        return false;
    }
    tuning = static_cast<DenoxTuning>(selected);
    return true;
}

DNXModelHandle denox_compile(const ContextHandle& context,
                             const std::string& onnx,
                             const std::string& name,
                             const DenoxTuning tuning) {
    const ONNXInterface tensors = onnx_read_interface(onnx);
    const vk::PhysicalDeviceProperties& device =
        context->get_physical_device()->get_properties().get_properties2().properties;

    std::vector<std::string> options = {"--device", std::string(device.deviceName.data())};
    const auto add_option = [&](const std::string& option, const std::string& value) {
        options.emplace_back(option);
        for (const auto* names : {&tensors.inputs, &tensors.outputs}) {
            for (const std::string& name : *names) {
                options.emplace_back(fmt::format("{}={}", name, value));
            }
        }
    };
    add_option("--type", "f16");
    add_option("--format", "hwc");
    add_option("--storage", "ssbo");
    options.insert(options.end(), {"--opt", "3", "--max-samples=10", "--relative-error=1"});
    if (tuning == DenoxTuning::Quick) {
        options.insert(options.end(), {"--min-samples=2", "--batch-size=10"});
    } else {
        options.emplace_back("--min-samples=10");
    }
    options.emplace_back("--shape");
    for (uint32_t i = 0; i < tensors.inputs.size(); i++) {
        options.emplace_back(fmt::format("{}=H{}:W{}:C{}", tensors.inputs[i], i, i, i));
    }
    // the extent the shaders are measured at, the network runs at any
    options.emplace_back("--assume");
    for (uint32_t i = 0; i < tensors.inputs.size(); i++) {
        options.emplace_back(fmt::format("H{}=1080", i));
        options.emplace_back(fmt::format("W{}=1920", i));
    }

    const std::string executable = denox_find_executable();
    if (executable.empty()) {
        throw std::runtime_error{
            fmt::format("denox not found: build merian with CMake available, add denox "
                        "(https://github.com/kistenklaus/denox) to PATH or set {}",
                        ENV_EXECUTABLE)};
    }

    // the driver decides which shaders are the fastest
    uint64_t hash = fnv1a64(onnx, 14695981039346656037ull);
    hash = fnv1a64(FileLoader::load_file_as_string(executable), hash);
    hash = fnv1a64(fmt::format("{}", fmt::join(options, " ")), hash);
    hash = fnv1a64(fmt::format("{} {} {}", device.vendorID, device.deviceID, device.driverVersion),
                   hash);
    const std::filesystem::path cached =
        cache_directory() / fmt::format("{}-{:016x}.dnx", name, hash);
    if (std::filesystem::exists(cached)) {
        try {
            return DNXModel::create(FileLoader::load_file_as_blob(cached));
        } catch (const std::runtime_error& e) {
            SPDLOG_WARN("compiling {} again, {} is unusable: {}", name, cached.string(), e.what());
        }
    }

    std::filesystem::create_directories(cached.parent_path());
    // other processes may compile the same network
    std::filesystem::path onnx_file = cached;
    onnx_file.replace_extension(fmt::format(".{:08x}.onnx", std::random_device{}()));
    std::filesystem::path unfinished = onnx_file;
    unfinished.replace_extension(".dnx");
    defer {
        std::error_code ignored;
        std::filesystem::remove(onnx_file, ignored);
        std::filesystem::remove(unfinished, ignored);
    };
    std::ofstream stream(onnx_file, std::ios::binary);
    stream << onnx;
    stream.close();
    if (!stream) {
        throw std::runtime_error{fmt::format("cannot write {}", onnx_file.string())};
    }

    std::vector<std::string> command = {executable, "compile", onnx_file.string()};
    command.insert(command.end(), options.begin(), options.end());
    command.insert(command.end(), {"-o", unfinished.string()});

    SPDLOG_INFO("compiling {} for {} with denox, this is done once and takes a while", name,
                device.deviceName.data());
    const Stopwatch duration;
    run(command);
    const DNXModelHandle model = DNXModel::create(FileLoader::load_file_as_blob(unfinished));
    std::filesystem::rename(unfinished, cached);
    SPDLOG_INFO("compiled {} in {:.1f} s", name, duration.seconds());
    return model;
}

} // namespace merian
