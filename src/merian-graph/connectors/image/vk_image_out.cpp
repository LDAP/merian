#include "merian-graph/connectors/image/vk_image_out.hpp"
#include "merian-graph/graph/errors.hpp"

namespace merian {

VkImageOut::VkImageOut(const uint32_t array_size) : array_size(array_size) {}

uint32_t VkImageOut::get_array_size() const {
    return array_size;
}

std::optional<vk::ImageCreateInfo> VkImageOut::get_create_info(const uint32_t /*index*/) const {
    return std::nullopt;
}

std::string VkImageOut::get_description() const {
    const std::optional<vk::ImageCreateInfo> create_info = get_create_info();
    if (!create_info) {
        return {};
    }
    std::string description = fmt::format("{}, {} x {}", vk::to_string(create_info->format),
                                          create_info->extent.width, create_info->extent.height);
    if (create_info->extent.depth > 1) {
        description += fmt::format(" x {}", create_info->extent.depth);
    }
    if (create_info->mipLevels > 1) {
        description += fmt::format(", {} mip levels", create_info->mipLevels);
    }
    if (create_info->arrayLayers > 1) {
        description += fmt::format(", {} layers", create_info->arrayLayers);
    }
    if (get_array_size() > 1) {
        description += fmt::format(", array of {}", get_array_size());
    }
    return description;
}

// Throws node_error if create infos were not supplied.
vk::ImageCreateInfo VkImageOut::get_create_info_or_throw(const uint32_t index) const {
    std::optional<vk::ImageCreateInfo> optional_infos = get_create_info(index);
    if (!optional_infos.has_value()) {
        throw graph_errors::node_error{"create infos were not provided by connector"};
    }
    return *optional_infos;
}

} // namespace merian
