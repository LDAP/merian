#pragma once

#include "merian-graph/connectors/buffer/tensor_out.hpp"
#include "merian-graph/connectors/buffer/vk_buffer_in.hpp"

namespace merian {

class TensorIn;
using TensorInHandle = std::shared_ptr<TensorIn>;

// Receives a buffer that holds tensors.
class TensorIn : public VkBufferIn, public OutputAccessibleInputConnector<TensorOutHandle> {
  public:
    using output_connector_type = TensorOutHandle;
    using OutputAccessibleInputConnector<TensorOutHandle>::output_connector;

    // Describes the received tensors with these names and the unnamed ones; with no names, all.
    explicit TensorIn(const std::vector<std::string>& names);

    bool can_receive_from(const OutputConnectorHandle& output) const override;

    void on_connect_output(const OutputConnectorHandle& output) override;

    std::string get_description() const override;

  public:
    static TensorInHandle create(const std::vector<std::string>& names = {});

  private:
    const std::vector<std::string> names;
    std::weak_ptr<TensorOut> source;
};

} // namespace merian
