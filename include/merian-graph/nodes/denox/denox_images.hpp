#pragma once

#include "merian-graph/connectors/buffer/vk_buffer_in.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_out_managed.hpp"
#include "merian-graph/connectors/image/vk_image_in_sampled.hpp"
#include "merian-graph/connectors/image/vk_image_out_managed.hpp"
#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/compute_node/compute_kernel.hpp"
#include "merian-graph/nodes/denox/denox_network.hpp"

#include "merian/vk/pipeline/specialization_info.hpp"

namespace merian {

// The layout of a half precision HWC tensor for shaders.
struct DenoxTensorLayout {
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t channels = 0;
    uint32_t offset = 0;

    // Throws node_error if the tensor is laid out differently.
    static DenoxTensorLayout create(const DenoxNetwork& network, const DNXModel::Tensor& tensor);
};

// Converts an image per input of a DenoxNetwork to its tensor, or a tensor per output to an image.
// Connectors: "image_<index>" and "tensor_<index>".
class DenoxImages : public Node {
  protected:
    static constexpr uint32_t LOCAL_SIZE = 16;

    DenoxImages(const std::string& shader);

  public:
    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    NodeStatusFlags on_connected(const NodeIOLayout& io_layout,
                                 const NodeIO& io,
                                 const NodeConnectionInfo& info,
                                 Submission& submission) override;

    void set_network(const DenoxNetworkHandle& network);

  protected:
    void dispatch(const NodeIO& io,
                  const NodeProcessInfo& info,
                  Submission& submission,
                  const uint32_t index,
                  const TextureHandle& image,
                  const BufferHandle& tensor);

    DenoxNetworkHandle network;
    std::vector<DenoxTensorLayout> layouts;

  private:
    const std::string shader;

    Versioned<SpecializationInfo> spec_info;
    std::vector<std::unique_ptr<ComputeKernel>> kernels;
};

class DenoxInputImages : public DenoxImages {
  public:
    DenoxInputImages();

    std::vector<InputConnectorDescriptor> describe_inputs() override;

    std::vector<OutputConnectorDescriptor> describe_outputs(const NodeIOLayout& io_layout) override;

    [[nodiscard]] NodeStatusFlags
    process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) override;

  private:
    std::vector<VkSampledImageInHandle> con_images;
    std::vector<ManagedVkBufferOutHandle> con_tensors;
};

class DenoxOutputImages : public DenoxImages {
  public:
    DenoxOutputImages();

    std::vector<InputConnectorDescriptor> describe_inputs() override;

    std::vector<OutputConnectorDescriptor> describe_outputs(const NodeIOLayout& io_layout) override;

    [[nodiscard]] NodeStatusFlags
    process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) override;

  private:
    std::vector<VkBufferInHandle> con_tensors;
    std::vector<ManagedVkImageOutHandle> con_images;
};

} // namespace merian
