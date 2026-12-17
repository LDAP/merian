#pragma once

#include "connector_output.hpp"

#include "merian/utils/pointer.hpp"

namespace merian {

// The base class for all input connectors.
class InputConnector : public Connector {

  public:
    // Whether the input can receive from the output. Side-effect free.
    virtual bool can_receive_from([[maybe_unused]] const OutputConnectorHandle& output) const {
        return true;
    }

    // Called for each connection, with an output it can receive from.
    virtual void on_connect_output([[maybe_unused]] const OutputConnectorHandle& output) {}

    // What it receives, such as the part of a buffer it uses; empty if unknown.
    virtual std::string get_description() const {
        return {};
    }

    void properties(Properties& config) override {
        if (const std::string description = get_description(); !description.empty()) {
            config.output_text(description);
        }
    }
};

using InputConnectorHandle = std::shared_ptr<InputConnector>;

/**
 * @brief      Mixin for input connectors that allows accessing the connected output.
 *
 * For optional inputs only the descriptor related methods are called to provide a dummy
 * binding.
 *
 * @tparam     The corresponding output connector type.
 * @tparam     ResourceAccessType  defines how nodes can access the underlying resource of this
 * connector. If the type is void, access is not possible.
 */
template <typename OutputConnectorType> class OutputAccessibleInputConnector {
  public:
    using output_connector_type = OutputConnectorType;

    OutputAccessibleInputConnector() {}

    virtual OutputConnectorType output_connector(const OutputConnectorHandle& output) const {
        return debugable_ptr_cast<typename OutputConnectorType::element_type>(output);
    }
};

template <typename OutputConnectorType, typename ResourceAccessType = void>
using OutputAccessibleInputConnectorHandle =
    std::shared_ptr<OutputAccessibleInputConnector<OutputConnectorType>>;

} // namespace merian
