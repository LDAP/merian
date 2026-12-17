#pragma once

#include "merian-graph/graph/node.hpp"
#include "merian-graph/nodes/denox/denox.hpp"
#include "merian-graph/nodes/oidn/oidn_exposure.hpp"
#include "merian-graph/nodes/oidn/oidn_images.hpp"

namespace merian {

// Open Image Denoise (Afra 2025, https://www.openimagedenoise.org), compiled by denox.
class OIDN : public Node {
  public:
    OIDN();

    DeviceSupportInfo query_device_support(const DeviceSupportQueryInfo& query_info) override;

    Subgraph describe_subgraph() override;

    NodeStatusFlags properties(Properties& config) override;

  private:
    enum class Quality : uint8_t {
        Fast,
        Balanced,
    };

    // of the selected quality
    void set_denox_onnx();

    Quality quality = Quality::Fast;
    DenoxTuning tuning = DenoxTuning::Quick;

    const std::shared_ptr<OIDNExposure> exposure = std::make_shared<OIDNExposure>();
    const std::shared_ptr<OIDNEncode> encode = std::make_shared<OIDNEncode>();
    const std::shared_ptr<DenoxNode> denox = std::make_shared<DenoxNode>();
    const std::shared_ptr<OIDNDecode> decode = std::make_shared<OIDNDecode>();
};

} // namespace merian
