#pragma once

#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/denox/denox_compiler.hpp"
#include "merian-graph/nodes/denox/denox_network.hpp"

#include <functional>

namespace merian {

// Runs a neural network on tensors. Its inputs and outputs are named like the network's, the
// received tensors set the input extents.
class DenoxNode : public Node {
  public:
    using LoadONNX = std::function<std::string(const ContextHandle& context)>;

    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    void initialize(const ContextHandle& context,
                    const ResourceAllocatorHandle& allocator) override;

    Subgraph describe_subgraph() override;

    NodeStatusFlags properties(Properties& config) override;

    // Runs this ONNX instead of the file in its properties.
    void set_onnx(const std::string& name, const LoadONNX& load);

    void set_tuning(const DenoxTuning tuning);

  private:
    DenoxNetworkHandle load_network() const;

    ContextHandle context;

    std::string config_path;
    DenoxTuning tuning = DenoxTuning::Quick;
    // set by set_onnx
    std::string onnx_name;
    LoadONNX load_onnx;

    // null until loaded
    DenoxNetworkHandle network;
    // why loading failed, until a property changes
    std::string load_error;
};

} // namespace merian
