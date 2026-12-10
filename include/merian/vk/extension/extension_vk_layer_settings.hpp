#pragma once

#include "merian/vk/extension/extension.hpp"

#include <string>
#include <vector>
#include <vulkan/vulkan.hpp>

namespace merian {

class ExtensionVkLayerSettings : public ContextExtension {
  public:
    static constexpr const char* name = "merian-layer-settings";

    inline static const vk::LayerSettingEXT ENABLE_VALIDATION_LAYER_PRINTF{
        "VK_LAYER_KHRONOS_validation",
        "enables",
        vk::LayerSettingTypeEXT::eString,
        1,
        &"VK_VALIDATION_FEATURE_ENABLE_DEBUG_PRINTF_EXT",
    };

  public:
    // Default constructor for registry
    ExtensionVkLayerSettings() = default;

    // Parameterized constructor (for direct instantiation)
    ExtensionVkLayerSettings(const vk::ArrayProxy<vk::LayerSettingEXT>& settings);

    // Configuration method (called after construction from registry)
    void set_layer_settings(const vk::ArrayProxy<vk::LayerSettingEXT>& layer_settings);

    // Appends to the values of a string list setting, merged with the ones of set_layer_settings.
    void add_layer_setting(const std::string& layer_name,
                           const std::string& key,
                           const std::vector<std::string>& values);

    // Overrides
    InstanceSupportInfo query_instance_support(const InstanceSupportQueryInfo& query_info) override;

    void* pnext_instance_create_info(void* const p_next) override;

  private:
    struct StringListSetting {
        std::string layer_name;
        std::string key;
        std::vector<std::string> values;
        std::vector<const char*> value_pointers;
    };

    std::vector<vk::LayerSettingEXT> settings;
    std::vector<StringListSetting> string_list_settings;

    std::vector<vk::LayerSettingEXT> merged_settings;
    vk::LayerSettingsCreateInfoEXT layer_settings_create_info;
};

} // namespace merian
