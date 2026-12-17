#pragma once

#include <vulkan/vulkan.hpp>

#include <cstdint>
#include <string>

namespace merian {

enum class TensorFormat : uint8_t {
    HWC,
    CHW,
    // channels in blocks of 8, padded
    CHWC8,
};

enum class TensorType : uint8_t {
    F16,
    F32,
};

const char* format_as(const TensorFormat format);

const char* format_as(const TensorType type);

// A tensor in a buffer.
struct TensorInfo {
    // empty if unnamed
    std::string name;
    TensorFormat format = TensorFormat::HWC;
    TensorType type = TensorType::F16;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    // in bytes, of its first element in the buffer
    vk::DeviceSize offset = 0;

    // in bytes, without the offset
    vk::DeviceSize get_size() const;

    std::string get_description() const;

    bool operator==(const TensorInfo&) const = default;
};

} // namespace merian
