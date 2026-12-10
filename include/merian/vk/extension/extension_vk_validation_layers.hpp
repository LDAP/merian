#pragma once

#include "merian/vk/extension/extension.hpp"

#include <vulkan/vulkan.hpp>

namespace merian {

class ExtensionVkValidationLayers : public ContextExtension {

  public:
    static constexpr const char* name = "merian-validation-layers";

    ExtensionVkValidationLayers() = default;

    std::vector<std::string> request_extensions() override;

    InstanceSupportInfo query_instance_support(const InstanceSupportQueryInfo& query_info) override;
};

} // namespace merian
