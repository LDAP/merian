#include "merian-graph/connectors/buffer/tensor_info.hpp"

#include "merian/utils/string.hpp"

#include <fmt/format.h>

#include <array>

namespace merian {

const char* format_as(const TensorFormat format) {
    constexpr std::array NAMES{"HWC", "CHW", "CHWC8"};
    return NAMES[static_cast<uint32_t>(format)];
}

const char* format_as(const TensorType type) {
    constexpr std::array NAMES{"f16", "f32"};
    return NAMES[static_cast<uint32_t>(type)];
}

vk::DeviceSize TensorInfo::get_size() const {
    const vk::DeviceSize element_size = type == TensorType::F16 ? 2 : 4;
    const vk::DeviceSize padded_channels =
        format == TensorFormat::CHWC8 ? (channels + 7) / 8 * 8 : channels;
    return static_cast<vk::DeviceSize>(width) * height * padded_channels * element_size;
}

std::string TensorInfo::get_description() const {
    std::string description = fmt::format("{}{} x {} x {} {} {}", name.empty() ? "" : name + ": ",
                                          width, height, channels, type, format);
    if (offset > 0) {
        description += fmt::format(" at {}", format_size(offset));
    }
    return description;
}

} // namespace merian
