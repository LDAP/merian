#pragma once

#include "merian-graph/nodes/denox/dnx_model.hpp"
#include "merian/utils/properties.hpp"
#include "merian/vk/context.hpp"

#include <string>

namespace merian {

// How long denox measures the candidate shaders on the device.
enum class DenoxTuning : uint8_t {
    Quick,
    Thorough,
};

// Returns true if it changed.
bool config_denox_tuning(Properties& config, DenoxTuning& tuning);

// Looks up $MERIAN_DENOX, the bundled executables, then PATH. Returns empty if none are found.
std::string denox_find_executable();

// Compiles an ONNX model for the device, or loads it from the cache in the user's cache directory.
// Compiling takes a while and measures on the GPU: keep it idle. Inputs and outputs are half
// precision HWC buffers.
//
// Throws std::runtime_error.
DNXModelHandle denox_compile(const ContextHandle& context,
                             const std::string& onnx,
                             const std::string& name,
                             const DenoxTuning tuning);

} // namespace merian
