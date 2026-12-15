#pragma once

#include "merian-graph/connectors/buffer/vk_buffer_in.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_out_managed.hpp"
#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/denox/denox_network.hpp"

#include "merian/vk/pipeline/pipeline.hpp"

#include <array>

namespace merian {

// One dispatch of a DenoxNetwork.
class DenoxDispatch : public Node {
  public:
    // Without a network the node does nothing.
    DenoxDispatch(const std::weak_ptr<DenoxNetwork>& network = {}, const uint32_t index = 0);

    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    std::vector<InputConnectorDescriptor> describe_inputs() override;

    std::vector<OutputConnectorDescriptor> describe_outputs(const NodeIOLayout& io_layout) override;

    NodeStatusFlags on_connected(const NodeIOLayout& io_layout,
                                 const NodeIO& io,
                                 const NodeConnectionInfo& info,
                                 Submission& submission) override;

    [[nodiscard]] NodeStatusFlags
    process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) override;

    NodeStatusFlags properties(Properties& config) override;

  private:
    const DNXModel::Dispatch& get_dispatch(const DenoxNetwork& network) const {
        return network.get_model().get_dispatches()[index];
    }

    const std::weak_ptr<DenoxNetwork> network;
    const uint32_t index;

    // per buffer use, null where the other one is set
    std::vector<VkBufferInHandle> con_in;
    std::vector<ManagedVkBufferOutHandle> con_out;

    PipelineHandle pipeline;
    std::array<uint32_t, 3> group_count{};
    std::vector<uint8_t> push_constants;
    // per binding: the buffer use, or NONE for weights, and the range in the buffer
    std::vector<uint32_t> binding_uses;
    std::vector<vk::DescriptorBufferInfo> binding_infos;
};

} // namespace merian
