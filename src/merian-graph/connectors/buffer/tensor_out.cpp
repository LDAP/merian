#include "merian-graph/connectors/buffer/tensor_out.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/utils/string.hpp"

#include <algorithm>

namespace merian {

TensorOut::TensorOut(const std::vector<TensorInfo>& tensors,
                     const vk::BufferCreateInfo& create_info)
    : ManagedVkBufferOut(create_info), tensors(tensors) {}

const TensorInfo& TensorOut::get_tensor(const std::string& name) const {
    const auto named = std::ranges::find(tensors, name, &TensorInfo::name);
    if (named != tensors.end()) {
        return *named;
    }
    if (tensors.size() != 1) {
        throw graph_errors::node_error{
            fmt::format("no tensor {} among the {} in the buffer", name, tensors.size())};
    }
    return tensors.front();
}

std::string TensorOut::get_description() const {
    std::string description;
    for (const TensorInfo& tensor : tensors) {
        description += tensor.get_description() + "\n";
    }
    return description + fmt::format("in {}", format_size(create_info.size));
}

TensorOutHandle TensorOut::create(const std::vector<TensorInfo>& tensors,
                                  const vk::BufferCreateInfo& create_info) {
    return std::make_shared<TensorOut>(tensors, create_info);
}

} // namespace merian
