#pragma once

#include "merian-graph/connectors/buffer/tensor_info.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_out_managed.hpp"

#include <vector>

namespace merian {

class TensorOut;
using TensorOutHandle = std::shared_ptr<TensorOut>;

// Outputs a buffer that holds tensors, allocated and managed by the graph.
class TensorOut : public ManagedVkBufferOut {
  public:
    TensorOut(const std::vector<TensorInfo>& tensors, const vk::BufferCreateInfo& create_info);

    // The tensor with this name, else the only one. Throws node_error if there is none.
    const TensorInfo& get_tensor(const std::string& name = {}) const;

    std::string get_description() const override;

  public:
    static TensorOutHandle create(const std::vector<TensorInfo>& tensors,
                                  const vk::BufferCreateInfo& create_info);

  public:
    // all it holds at some point
    const std::vector<TensorInfo> tensors;
};

} // namespace merian
