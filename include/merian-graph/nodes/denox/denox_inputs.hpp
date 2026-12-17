#pragma once

#include "merian-graph/connectors/buffer/tensor_in.hpp"
#include "merian-graph/graph/node.hpp"

namespace merian {

class DenoxNetwork;

// Passes the tensors a DenoxNetwork receives on and sets its input extents from them.
class DenoxInputs : public Node {
  public:
    // Without a network the node does nothing.
    DenoxInputs(const std::weak_ptr<DenoxNetwork>& network = {});

    std::vector<InputConnectorDescriptor> describe_inputs() override;

    std::vector<OutputConnectorDescriptor> describe_outputs(const NodeIOLayout& io_layout) override;

  private:
    const std::weak_ptr<DenoxNetwork> network;

    std::vector<TensorInHandle> con_in;
};

} // namespace merian
