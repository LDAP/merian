#include "merian-graph/nodes/denox/denox_inputs.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian-graph/nodes/denox/denox_network.hpp"

namespace merian {

DenoxInputs::DenoxInputs(const std::weak_ptr<DenoxNetwork>& network) : network(network) {}

std::vector<InputConnectorDescriptor> DenoxInputs::describe_inputs() {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    std::vector<InputConnectorDescriptor> inputs;
    con_in.clear();
    for (uint32_t i = 0; i < network->get_model().get_inputs().size(); i++) {
        con_in.push_back(TensorIn::create({network->get_input(i).name}));
        inputs.push_back(
            {.name = network->get_input_name(i), .connector = con_in.back(), .in_place = true});
    }
    return inputs;
}

std::vector<OutputConnectorDescriptor>
DenoxInputs::describe_outputs(const NodeIOLayout& io_layout) {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    std::vector<const TensorInfo*> received;
    std::vector<vk::Extent2D> extents;
    for (uint32_t i = 0; i < con_in.size(); i++) {
        const TensorOutHandle tensors = io_layout[con_in[i]];
        received.push_back(&tensors->get_tensor(network->get_input(i).name));
        extents.emplace_back(received.back()->width, received.back()->height);
    }
    network->set_input_extents(extents);

    for (uint32_t i = 0; i < con_in.size(); i++) {
        const DNXModel::Tensor& tensor = network->get_input(i);
        const TensorInfo expected = network->get_tensor_info(tensor);
        TensorInfo actual = *received[i];
        actual.name = expected.name;
        if (actual != expected) {
            throw graph_errors::node_error{fmt::format("{} receives {}, expected {}", tensor.name,
                                                       received[i]->get_description(),
                                                       expected.get_description())};
        }
        const vk::DeviceSize size = io_layout[con_in[i]]->get_create_info_or_throw().size;
        const vk::DeviceSize needed = network->get_buffer_create_info(tensor.buffer).size;
        if (size < needed) {
            throw graph_errors::node_error{
                fmt::format("{} receives {} bytes, expected {}", tensor.name, size, needed)};
        }
    }
    return {};
}

} // namespace merian
