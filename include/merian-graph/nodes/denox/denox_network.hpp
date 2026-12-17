#pragma once

#include "merian-graph/connectors/buffer/tensor_out.hpp"
#include "merian-graph/graph/subgraph.hpp"
#include "merian-graph/nodes/denox/dnx_model.hpp"
#include "merian/vk/command/submission.hpp"
#include "merian/vk/extension/extension.hpp"
#include "merian/vk/memory/resource_allocator.hpp"

#include <vulkan/vulkan.hpp>

#include <memory>
#include <string>
#include <vector>

namespace merian {

class DenoxDispatch;
class DenoxInputs;
class DenoxNetwork;
using DenoxNetworkHandle = std::shared_ptr<DenoxNetwork>;

// A DNX model as part of a graph: a child node per dispatch, connected through the buffers of its
// tensors.
class DenoxNetwork {
  public:
    // What a dispatch does with a buffer that the graph manages.
    struct BufferUse {
        uint32_t buffer;
        // names the connector, unique in the network
        std::string name;
        bool reads;
        bool writes;
        // outputs the buffer instead of writing the one it receives
        bool creates;
        // of the tensors it binds in the buffer
        std::vector<std::string> tensors;
        // where the received buffer comes from: a dispatch, or an input if it is none
        uint32_t source_dispatch = DNXModel::NONE;
        uint32_t source_input = DNXModel::NONE;
    };

    static DenoxNetworkHandle create(const DNXModelHandle& model);

    // What the shaders denox generates may require.
    static DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info);

    // Adds the dispatches. Takes the outputs ("child.connector") that provide the network's
    // inputs and returns those that carry its outputs.
    std::vector<std::string> add_to(Subgraph& subgraph,
                                    const std::vector<std::string>& inputs) const;

    // In the order of the network's inputs. Throws node_error if the network does not support them.
    void set_input_extents(const std::vector<vk::Extent2D>& extents);

    // --- valid once the extents are set ---

    int64_t get_value(const DNXModel::Size& size) const;

    // Throws node_error if it is negative.
    vk::DeviceSize get_size(const DNXModel::Size& size) const;

    vk::BufferCreateInfo get_buffer_create_info(const uint32_t buffer) const;

    // Those the buffer holds, without weights.
    std::vector<TensorInfo> get_buffer_tensors(const uint32_t buffer) const;

    TensorInfo get_tensor_info(const DNXModel::Tensor& tensor) const;

    // --------------------------------------

    const DNXModel& get_model() const {
        return *model;
    }

    const DNXModel::Tensor& get_input(const uint32_t index) const {
        return model->get_tensors()[model->get_inputs().at(index)];
    }

    const DNXModel::Tensor& get_output(const uint32_t index) const {
        return model->get_tensors()[model->get_outputs().at(index)];
    }

    // Of the connector that receives the input.
    const std::string& get_input_name(const uint32_t index) const {
        return input_names.at(index);
    }

    const std::vector<BufferUse>& get_buffer_uses(const uint32_t dispatch) const {
        return buffer_uses[dispatch];
    }

    // Uploads the weights with the first call.
    void ensure_weights(const ResourceAllocatorHandle& allocator, Submission& submission);

    // The constant tensor in the buffer of all weights.
    vk::DescriptorBufferInfo get_weights(const uint32_t tensor) const;

  private:
    DenoxNetwork(const DNXModelHandle& model);

    const DNXModelHandle model;

    // per dispatch
    std::vector<std::vector<BufferUse>> buffer_uses;
    std::shared_ptr<DenoxInputs> inputs;
    std::vector<std::shared_ptr<DenoxDispatch>> dispatches;
    std::vector<std::string> input_names;
    // per output of the network
    std::vector<std::string> outputs;

    std::vector<int64_t> values;

    BufferHandle weights;
    // per tensor
    std::vector<vk::DeviceSize> weight_offsets;
};

} // namespace merian
