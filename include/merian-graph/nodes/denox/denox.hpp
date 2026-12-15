#pragma once

#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/denox/denox_compiler.hpp"
#include "merian-graph/nodes/denox/denox_images.hpp"
#include "merian-graph/nodes/denox/denox_network.hpp"

namespace merian {

// Runs a neural network on images with up to 4 channels. Its inputs and outputs are named like the
// network's.
class DenoxNode : public Node {
  public:
    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    void initialize(const ContextHandle& context,
                    const ResourceAllocatorHandle& allocator) override;

    Subgraph describe_subgraph() override;

    NodeStatusFlags properties(Properties& config) override;

  private:
    ContextHandle context;

    std::string config_path;
    DenoxTuning tuning = DenoxTuning::Quick;

    const std::shared_ptr<DenoxInputImages> input_images = std::make_shared<DenoxInputImages>();
    const std::shared_ptr<DenoxOutputImages> output_images = std::make_shared<DenoxOutputImages>();

    // null until loaded
    DenoxNetworkHandle network;
    // why loading failed, until a property changes
    std::string load_error;
};

} // namespace merian
