#include "merian-graph/connectors/buffer/tensor_in.hpp"

#include <algorithm>

namespace merian {

TensorIn::TensorIn(const std::vector<std::string>& names) : names(names) {}

bool TensorIn::can_receive_from(const OutputConnectorHandle& output) const {
    return std::dynamic_pointer_cast<TensorOut>(output) != nullptr;
}

void TensorIn::on_connect_output(const OutputConnectorHandle& output) {
    VkBufferIn::on_connect_output(output);
    source = std::dynamic_pointer_cast<TensorOut>(output);
}

std::string TensorIn::get_description() const {
    const TensorOutHandle tensors = source.lock();
    if (!tensors) {
        return {};
    }
    std::string description;
    for (const TensorInfo& tensor : tensors->tensors) {
        if (names.empty() || tensor.name.empty() ||
            std::ranges::find(names, tensor.name) != names.end()) {
            description += (description.empty() ? "" : "\n") + tensor.get_description();
        }
    }
    return description;
}

TensorInHandle TensorIn::create(const std::vector<std::string>& names) {
    return std::make_shared<TensorIn>(names);
}

} // namespace merian
