#pragma once

#include "merian-graph/connectors/buffer/vk_buffer_out_managed.hpp"
#include "merian-graph/connectors/image/vk_image_in_sampled.hpp"
#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/compute_node/compute_kernel.hpp"

#include <optional>

namespace merian {

// Measures the log-average luminance an image has to be exposed for.
class OIDNExposure : public Node {
  private:
    static constexpr uint32_t LOCAL_SIZE = 8;

  public:
    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    std::vector<InputConnectorDescriptor> describe_inputs() override;

    std::vector<OutputConnectorDescriptor> describe_outputs(const NodeIOLayout& io_layout) override;

    NodeStatusFlags on_connected(const NodeIOLayout& io_layout,
                                 const NodeIO& io,
                                 const NodeConnectionInfo& info,
                                 Submission& submission) override;

    [[nodiscard]] NodeStatusFlags
    process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) override;

  private:
    const VkSampledImageInHandle con_src = VkSampledImageIn::create();

    ManagedVkBufferOutHandle con_luminance;

    Versioned<SpecializationInfo> spec_info;
    std::optional<ComputeKernel> kernel;
};

} // namespace merian
