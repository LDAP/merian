#pragma once

#include "merian-graph/connectors/buffer/tensor_in.hpp"
#include "merian-graph/connectors/buffer/tensor_out.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_in.hpp"
#include "merian-graph/connectors/image/vk_image_in_sampled.hpp"
#include "merian-graph/connectors/image/vk_image_out_managed.hpp"
#include "merian-graph/graph/node.hpp"
#include "merian-graph/graph/node_events.hpp"
#include "merian-graph/nodes/compute_node/compute_kernel.hpp"
#include "merian-graph/objects/gbuffer_object.hpp"

#include <optional>

namespace merian {

// Converts between images and the tensors of Open Image Denoise.
class OIDNImages : public Node {
  protected:
    static constexpr uint32_t LOCAL_SIZE = 16;

  protected:
    void create_kernel(const NodeIOLayout& io_layout,
                       const NodeIO& io,
                       const SlangCompositionHandle& composition);

    template <typename PushConstant>
    void dispatch(const NodeIO& io,
                  const NodeProcessInfo& info,
                  Submission& submission,
                  const PushConstant& push_constant) {
        const PipelineHandle pipeline = kernel->bind(io, info, submission);
        const CommandBufferHandle& cmd = submission.get_cmd();
        cmd->push_constant(pipeline, push_constant);
        cmd->dispatch(vk::Extent2D{layout.width, layout.height}, LOCAL_SIZE, LOCAL_SIZE);
    }

    // as the shaders index the tensor, in elements
    struct Layout {
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t channels = 0;
        uint32_t offset = 0;
    };
    Layout layout;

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

    NodeStatusFlags properties(Properties& config) override;

  private:
    struct PushConstant {
        Layout layout;
        float frame_weight;
    };

    const VkSampledImageInHandle con_src = VkSampledImageIn::create();
    const VkSampledImageInHandle con_prev_color = VkSampledImageIn::create();
    const VkSampledImageInHandle con_prev_features = VkSampledImageIn::create();
    const GBufferInHandle con_gbuffer =
        GBufferIn::create({{{GBufferField::Albedo}}, {{GBufferField::Normal}}});

    TensorOutHandle con_tensor;
    ManagedVkImageOutHandle con_color;
    ManagedVkImageOutHandle con_features;

    bool accumulate = true;
    uint32_t history_length = 0;

    NodeEvents events{{{"clear", [this] { history_length = 0; },
                        "/user/clear,//geometry_changed,//transform_changed,//camera_changed,"
                        "//bounces_changed"}}};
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
    const TensorInHandle con_tensor = TensorIn::create();

    ManagedVkImageOutHandle con_out;
};

} // namespace merian
