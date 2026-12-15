#pragma once

#include "merian-graph/connectors/buffer/vk_buffer_in.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_out_managed.hpp"
#include "merian-graph/connectors/image/vk_image_in_sampled.hpp"
#include "merian-graph/connectors/image/vk_image_out_managed.hpp"
#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/compute_node/compute_kernel.hpp"
#include "merian-graph/nodes/denox/denox_images.hpp"
#include "merian-graph/objects/gbuffer_object.hpp"

#include <optional>

namespace merian {

// Converts between images and the tensors of Open Image Denoise.
class OIDNImages : public Node {
  protected:
    static constexpr uint32_t LOCAL_SIZE = 16;

  public:
    void set_network(const DenoxNetworkHandle& network);

  protected:
    void create_kernel(const NodeIOLayout& io_layout,
                       const NodeIO& io,
                       const SlangCompositionHandle& composition);

    void dispatch(const NodeIO& io, const NodeProcessInfo& info, Submission& submission);

    DenoxNetworkHandle network;
    DenoxTensorLayout layout;

    const VkBufferInHandle con_luminance = VkBufferIn::create();

  private:
    Versioned<SpecializationInfo> spec_info;
    std::optional<ComputeKernel> kernel;
};

class OIDNEncode : public OIDNImages {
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
    const GBufferInHandle con_gbuffer =
        GBufferIn::create({{{GBufferField::Albedo}}, {{GBufferField::Normal}}});

    ManagedVkBufferOutHandle con_tensor;
};

class OIDNDecode : public OIDNImages {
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
    const VkBufferInHandle con_tensor = VkBufferIn::create();

    ManagedVkImageOutHandle con_out;
};

} // namespace merian
