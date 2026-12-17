#include "merian-graph/connectors/buffer/vk_buffer_out.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/utils/string.hpp"

namespace merian {

VkBufferOut::VkBufferOut(const uint32_t array_size) : array_size(array_size) {}

uint32_t VkBufferOut::get_array_size() const {
    return array_size;
}

std::optional<vk::BufferCreateInfo> VkBufferOut::get_create_info(const uint32_t /*index*/) const {
    return std::nullopt;
}

std::string VkBufferOut::get_description() const {
    const std::optional<vk::BufferCreateInfo> create_info = get_create_info();
    if (!create_info) {
        return {};
    }
    std::string description = format_size(create_info->size);
    if (get_array_size() > 1) {
        description += fmt::format(", array of {}", get_array_size());
    }
    return description;
}

// Throws node_error if create infos were not supplied.
vk::BufferCreateInfo VkBufferOut::get_create_info_or_throw(const uint32_t index) const {
    std::optional<vk::BufferCreateInfo> optional_infos = get_create_info(index);
    if (!optional_infos.has_value()) {
        throw graph_errors::node_error{"create infos were not provided by connector"};
    }
    return *optional_infos;
}

} // namespace merian
