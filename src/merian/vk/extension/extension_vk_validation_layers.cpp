#include "merian/vk/extension/extension_vk_validation_layers.hpp"

#include "merian/utils/string.hpp"
#include "merian/vk/context.hpp"
#include "merian/vk/extension/extension_vk_layer_settings.hpp"

#include <spdlog/spdlog.h>
#include <string_view>

namespace merian {

namespace {

constexpr const char* VALIDATION_LAYER_NAME = "VK_LAYER_KHRONOS_validation";

// An older layer reports the structures of newer Vulkan headers as unknown.
bool validation_layer_outdated() {
    for (const vk::LayerProperties& layer : vk::enumerateInstanceLayerProperties()) {
        if (std::string_view(layer.layerName.data()) == VALIDATION_LAYER_NAME) {
            return layer.specVersion < VK_HEADER_VERSION_COMPLETE;
        }
    }
    return false;
}

} // namespace

std::vector<std::string> ExtensionVkValidationLayers::request_extensions() {
    std::vector<std::string> extensions = {"merian-debug-utils"};
    if (validation_layer_outdated()) {
        extensions.emplace_back(ExtensionVkLayerSettings::name);
    }
    return extensions;
}

InstanceSupportInfo
ExtensionVkValidationLayers::query_instance_support(const InstanceSupportQueryInfo& query_info) {
    if (!query_info.supported_layers.contains(VALIDATION_LAYER_NAME)) {
        return InstanceSupportInfo{false, fmt::format("{} not available", VALIDATION_LAYER_NAME)};
    }

    if (validation_layer_outdated()) {
        const auto layer_settings =
            query_info.extension_container.get_context_extension<ExtensionVkLayerSettings>(true);
        if (layer_settings) {
            SPDLOG_INFO("{} is older than the Vulkan headers {}, filtering unknown structure "
                        "messages",
                        VALIDATION_LAYER_NAME, format_vk_api_version(VK_HEADER_VERSION_COMPLETE));
            layer_settings->add_layer_setting(VALIDATION_LAYER_NAME, "message_id_filter",
                                              {
                                                  "VUID-VkPhysicalDeviceProperties2-pNext-pNext",
                                                  "VUID-VkPhysicalDeviceFeatures2-pNext-pNext",
                                                  "VUID-VkDeviceCreateInfo-pNext-pNext",
                                              });
        }
    }

    return InstanceSupportInfo{true, "", {}, {VALIDATION_LAYER_NAME}};
}

} // namespace merian
