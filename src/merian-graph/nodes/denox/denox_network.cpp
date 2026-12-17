#include "merian-graph/nodes/denox/denox_network.hpp"
#include "merian-graph/nodes/denox/denox_dispatch.hpp"
#include "merian-graph/nodes/denox/denox_inputs.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/utils/alignment.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <unordered_set>

namespace merian {

namespace {

std::vector<std::string> buffer_names(const DNXModel& model) {
    std::vector<std::string> names(model.get_buffer_sizes().size());
    std::unordered_set<std::string> taken;
    for (const DNXModel::Tensor& tensor : model.get_tensors()) {
        if (!names[tensor.buffer].empty() || tensor.name.empty()) {
            continue;
        }
        std::string name = tensor.name;
        for (char& c : name) {
            c = std::isalnum(static_cast<unsigned char>(c)) != 0 ? c : '_';
        }
        if (taken.insert(name).second) {
            names[tensor.buffer] = name;
        }
    }
    for (uint32_t buffer = 0; buffer < names.size(); buffer++) {
        if (names[buffer].empty()) {
            names[buffer] = fmt::format("buffer_{}", buffer);
        }
    }
    return names;
}

std::string child_name(const DNXModel& model, const uint32_t dispatch) {
    const std::string& name = model.get_dispatches()[dispatch].name;
    return fmt::format("{:02} {}", dispatch, name.empty() ? "dispatch" : name);
}

} // namespace

DenoxNetworkHandle DenoxNetwork::create(const DNXModelHandle& model) {
    const DenoxNetworkHandle network(new DenoxNetwork(model));
    network->inputs = std::make_shared<DenoxInputs>(network);
    for (uint32_t index = 0; index < model->get_dispatches().size(); index++) {
        network->dispatches.push_back(std::make_shared<DenoxDispatch>(network, index));
    }
    return network;
}

DeviceSupportInfo
DenoxNetwork::query_device_support([[maybe_unused]] const DeviceSupportQueryInfo& query_info) {
#ifdef MERIAN_DENOX_ENABLED
    return DeviceSupportInfo::check(
        query_info,
        {"shaderFloat16", "storageBuffer16BitAccess", "subgroupSizeControl",
         "computeFullSubgroups"},
        {"pushDescriptor", "shaderInt16", "vulkanMemoryModel", "vulkanMemoryModelDeviceScope",
         "cooperativeMatrix"},
        {}, {"VK_KHR_cooperative_matrix"}, {"Float16", "StorageBuffer16BitAccess"},
        {"Int16", "GroupNonUniform", "GroupNonUniformVote", "GroupNonUniformArithmetic",
         "GroupNonUniformBallot", "GroupNonUniformShuffle", "GroupNonUniformShuffleRelative",
         "VulkanMemoryModel", "VulkanMemoryModelDeviceScope", "CooperativeMatrixKHR"},
        {}, {"SPV_KHR_cooperative_matrix"});
#else
    return DeviceSupportInfo{false, "denox support disabled at compile time (denox option)"};
#endif
}

DenoxNetwork::DenoxNetwork(const DNXModelHandle& model) : model(model) {
    const std::vector<DNXModel::Tensor>& tensors = model->get_tensors();
    const std::vector<std::string> names = buffer_names(*model);

    // what wrote each buffer last
    struct Writer {
        uint32_t dispatch = DNXModel::NONE;
        uint32_t input = DNXModel::NONE;
    };
    std::vector<Writer> writers(names.size());
    for (uint32_t input = 0; input < model->get_inputs().size(); input++) {
        writers[get_input(input).buffer].input = input;
        input_names.push_back(names[get_input(input).buffer]);
    }

    for (uint32_t index = 0; index < model->get_dispatches().size(); index++) {
        std::vector<BufferUse>& uses = buffer_uses.emplace_back();
        for (const DNXModel::Binding& binding : model->get_dispatches()[index].bindings) {
            const DNXModel::Tensor& tensor = tensors[binding.tensor];
            if (tensor.data != nullptr) {
                continue;
            }
            auto use = std::ranges::find(uses, tensor.buffer, &BufferUse::buffer);
            if (use == uses.end()) {
                uses.push_back({.buffer = tensor.buffer,
                                .name = names[tensor.buffer],
                                .reads = false,
                                .writes = false,
                                .creates = false});
                use = std::prev(uses.end());
            }
            use->reads |= binding.reads;
            use->writes |= binding.writes;
            if (std::ranges::find(use->tensors, tensor.name) == use->tensors.end()) {
                use->tensors.push_back(tensor.name);
            }
        }
        for (BufferUse& use : uses) {
            Writer& writer = writers[use.buffer];
            use.source_dispatch = writer.dispatch;
            use.source_input = writer.input;
            use.creates = writer.dispatch == DNXModel::NONE && writer.input == DNXModel::NONE;
            if (use.creates && use.reads) {
                throw std::runtime_error{
                    fmt::format("dispatch {} reads {} before it is written", index, use.name)};
            }
            if (use.writes) {
                writer = {.dispatch = index};
            }
        }
    }

    for (uint32_t output = 0; output < model->get_outputs().size(); output++) {
        const uint32_t buffer = get_output(output).buffer;
        if (writers[buffer].dispatch == DNXModel::NONE) {
            throw std::runtime_error{fmt::format("no dispatch writes output {}", output)};
        }
        outputs.push_back(
            fmt::format("{}.{}", child_name(*model, writers[buffer].dispatch), names[buffer]));
    }
}

std::vector<std::string> DenoxNetwork::add_to(Subgraph& subgraph,
                                              const std::vector<std::string>& inputs) const {
    subgraph.add_node("inputs", this->inputs);
    for (uint32_t i = 0; i < inputs.size(); i++) {
        subgraph.add_connection(inputs[i], fmt::format("inputs.{}", input_names[i]));
    }
    for (uint32_t index = 0; index < dispatches.size(); index++) {
        const std::string name = child_name(*model, index);
        subgraph.add_node(name, dispatches[index]);
        for (const BufferUse& use : buffer_uses[index]) {
            if (use.creates) {
                continue;
            }
            const std::string source =
                use.source_dispatch == DNXModel::NONE
                    ? fmt::format("inputs.{}", use.name)
                    : fmt::format("{}.{}", child_name(*model, use.source_dispatch), use.name);
            subgraph.add_connection(source, fmt::format("{}.{}", name, use.name));
        }
    }
    return outputs;
}

void DenoxNetwork::set_input_extents(const std::vector<vk::Extent2D>& extents) {
    try {
        values = model->evaluate(extents);
    } catch (const std::runtime_error& e) {
        throw graph_errors::node_error{e.what()};
    }
}

int64_t DenoxNetwork::get_value(const DNXModel::Size& size) const {
    return size(values);
}

vk::DeviceSize DenoxNetwork::get_size(const DNXModel::Size& size) const {
    const int64_t value = get_value(size);
    if (value < 0) {
        throw graph_errors::node_error{"the network does not support this extent"};
    }
    return static_cast<vk::DeviceSize>(value);
}

vk::BufferCreateInfo DenoxNetwork::get_buffer_create_info(const uint32_t buffer) const {
    return {
        {}, get_size(model->get_buffer_sizes()[buffer]), vk::BufferUsageFlagBits::eStorageBuffer};
}

std::vector<TensorInfo> DenoxNetwork::get_buffer_tensors(const uint32_t buffer) const {
    std::vector<TensorInfo> tensors;
    for (const DNXModel::Tensor& tensor : model->get_tensors()) {
        if (tensor.buffer == buffer && tensor.data == nullptr) {
            tensors.push_back(get_tensor_info(tensor));
        }
    }
    return tensors;
}

TensorInfo DenoxNetwork::get_tensor_info(const DNXModel::Tensor& tensor) const {
    return {
        .name = tensor.name,
        .format = tensor.format,
        .type = tensor.type,
        .width = static_cast<uint32_t>(get_size(tensor.width)),
        .height = static_cast<uint32_t>(get_size(tensor.height)),
        .channels = static_cast<uint32_t>(get_size(tensor.channels)),
        .offset = get_size(tensor.offset),
    };
}

void DenoxNetwork::ensure_weights(const ResourceAllocatorHandle& allocator,
                                  Submission& submission) {
    if (weights) {
        return;
    }
    const vk::DeviceSize alignment = allocator->get_context()
                                         ->get_physical_device()
                                         ->get_device_limits()
                                         .minStorageBufferOffsetAlignment;
    const std::vector<DNXModel::Tensor>& tensors = model->get_tensors();
    weight_offsets.assign(tensors.size(), 0);
    std::vector<uint8_t> data;
    for (uint32_t index = 0; index < tensors.size(); index++) {
        if (tensors[index].data != nullptr) {
            data.resize(align_ceil(data.size(), alignment));
            weight_offsets[index] = data.size();
            data.insert(data.end(), tensors[index].data,
                        tensors[index].data + tensors[index].data_size);
        }
    }
    if (data.empty()) {
        return;
    }
    const CommandBufferHandle& cmd = submission.get_cmd();
    weights = allocator->create_buffer(cmd, data, vk::BufferUsageFlagBits::eStorageBuffer,
                                       "denox weights");
    cmd->barrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
                 weights->buffer_barrier(vk::AccessFlagBits::eTransferWrite,
                                         vk::AccessFlagBits::eShaderRead));
}

vk::DescriptorBufferInfo DenoxNetwork::get_weights(const uint32_t tensor) const {
    return weights->get_descriptor_info(weight_offsets[tensor],
                                        model->get_tensors()[tensor].data_size);
}

} // namespace merian
