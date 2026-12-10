#include "merian/vk/extension/extension_vk_layer_settings.hpp"

#include <algorithm>

namespace merian {

ExtensionVkLayerSettings::ExtensionVkLayerSettings(
    const vk::ArrayProxy<vk::LayerSettingEXT>& settings)
    : settings(settings.begin(), settings.end()) {}

void ExtensionVkLayerSettings::set_layer_settings(
    const vk::ArrayProxy<vk::LayerSettingEXT>& layer_settings) {
    settings.assign(layer_settings.begin(), layer_settings.end());
}

void ExtensionVkLayerSettings::add_layer_setting(const std::string& layer_name,
                                                 const std::string& key,
                                                 const std::vector<std::string>& values) {
    auto it = std::ranges::find_if(string_list_settings, [&](const StringListSetting& setting) {
        return setting.layer_name == layer_name && setting.key == key;
    });
    if (it == string_list_settings.end()) {
        it = string_list_settings.insert(string_list_settings.end(),
                                         {.layer_name = layer_name, .key = key});
    }
    for (const std::string& value : values) {
        if (std::ranges::find(it->values, value) == it->values.end()) {
            it->values.emplace_back(value);
        }
    }
}

InstanceSupportInfo ExtensionVkLayerSettings::query_instance_support(
    [[maybe_unused]] const InstanceSupportQueryInfo& query_info) {
    InstanceSupportInfo info;
    info.required_extensions = {
        VK_EXT_LAYER_SETTINGS_EXTENSION_NAME,
    };
    return info;
}

void* ExtensionVkLayerSettings::pnext_instance_create_info(void* const p_next) {
    const auto is_merged = [&](const vk::LayerSettingEXT& setting) {
        return setting.type == vk::LayerSettingTypeEXT::eString &&
               std::ranges::any_of(string_list_settings, [&](const StringListSetting& list) {
                   return list.layer_name == setting.pLayerName && list.key == setting.pSettingName;
               });
    };

    merged_settings.clear();
    for (const vk::LayerSettingEXT& setting : settings) {
        if (!is_merged(setting)) {
            merged_settings.emplace_back(setting);
        }
    }

    for (StringListSetting& list : string_list_settings) {
        list.value_pointers.clear();
        for (const vk::LayerSettingEXT& setting : settings) {
            if (setting.type == vk::LayerSettingTypeEXT::eString &&
                list.layer_name == setting.pLayerName && list.key == setting.pSettingName) {
                const auto* const values = static_cast<const char* const*>(setting.pValues);
                list.value_pointers.insert(list.value_pointers.end(), values,
                                           values + setting.valueCount);
            }
        }
        for (const std::string& value : list.values) {
            list.value_pointers.emplace_back(value.c_str());
        }
        merged_settings.emplace_back(
            list.layer_name.c_str(), list.key.c_str(), vk::LayerSettingTypeEXT::eString,
            static_cast<uint32_t>(list.value_pointers.size()), list.value_pointers.data());
    }

    if (merged_settings.empty()) {
        return p_next;
    }
    layer_settings_create_info.setSettings(merged_settings);
    layer_settings_create_info.setPNext(p_next);
    return &layer_settings_create_info;
}

} // namespace merian
