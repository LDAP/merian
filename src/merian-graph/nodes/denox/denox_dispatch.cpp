#include "merian-graph/nodes/denox/denox_dispatch.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/shader/entry_point.hpp"
#include "merian/vk/descriptors/descriptor_set_layout_builder.hpp"
#include "merian/vk/pipeline/pipeline_compute.hpp"
#include "merian/vk/pipeline/pipeline_layout_builder.hpp"

#include <algorithm>
#include <cstring>

namespace merian {

namespace {

// A DNX file may be compiled for another device.
void check_device_support(const ContextHandle& context,
                          const DNXModel& model,
                          const DNXModel::Dispatch& dispatch) {
    if (model.needs_cooperative_matrix() && context->get_device()
                                                    ->get_enabled_features()
                                                    .get_cooperative_matrix_features_khr()
                                                    .cooperativeMatrix == VK_FALSE) {
        throw graph_errors::node_error{"the network needs cooperative matrices"};
    }
    if (dispatch.subgroup_size == 0) {
        return;
    }
    const vk::PhysicalDeviceSubgroupSizeControlProperties& sizes =
        context->get_physical_device()->get_properties().get_subgroup_size_control_properties();
    if (!(sizes.requiredSubgroupSizeStages & vk::ShaderStageFlagBits::eCompute) ||
        dispatch.subgroup_size < sizes.minSubgroupSize ||
        dispatch.subgroup_size > sizes.maxSubgroupSize) {
        throw graph_errors::node_error{
            fmt::format("the network needs a subgroup size of {}", dispatch.subgroup_size)};
    }
}

} // namespace

DenoxDispatch::DenoxDispatch(const std::weak_ptr<DenoxNetwork>& network, const uint32_t index)
    : network(network), index(index) {}

DeviceSupportInfo DenoxDispatch::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DenoxNetwork::query_device_support(query_info);
}

std::vector<InputConnectorDescriptor> DenoxDispatch::describe_inputs() {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    std::vector<InputConnectorDescriptor> inputs;
    con_in.clear();
    for (const DenoxNetwork::BufferUse& use : network->get_buffer_uses(index)) {
        con_in.push_back(use.creates ? nullptr : VkBufferIn::create());
        if (!use.creates) {
            inputs.push_back({.name = use.name,
                              .connector = con_in.back(),
                              .access = !use.writes ? ConnectorAccess::compute_read
                                        : use.reads ? ConnectorAccess::compute_read_write
                                                    : ConnectorAccess::compute_write,
                              .in_place = use.writes});
        }
    }
    return inputs;
}

std::vector<OutputConnectorDescriptor>
DenoxDispatch::describe_outputs([[maybe_unused]] const NodeIOLayout& io_layout) {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    std::vector<OutputConnectorDescriptor> outputs;
    con_out.clear();
    for (const DenoxNetwork::BufferUse& use : network->get_buffer_uses(index)) {
        con_out.push_back(nullptr);
        if (use.creates) {
            con_out.back() = ManagedVkBufferOut::create(
                {{},
                 network->get_size(network->get_model().get_buffer_sizes()[use.buffer]),
                 vk::BufferUsageFlagBits::eStorageBuffer});
            outputs.push_back({.name = use.name,
                               .connector = con_out.back(),
                               .access = ConnectorAccess::compute_write});
        }
    }
    return outputs;
}

DenoxDispatch::NodeStatusFlags
DenoxDispatch::on_connected([[maybe_unused]] const NodeIOLayout& io_layout,
                            const NodeIO& io,
                            [[maybe_unused]] const NodeConnectionInfo& info,
                            Submission& submission) {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    const DNXModel::Dispatch& dispatch = get_dispatch(*network);
    const ContextHandle& context = io.get_context();
    network->ensure_weights(io.get_allocator(), submission);

    if (!pipeline) {
        check_device_support(context, network->get_model(), dispatch);
        DescriptorSetLayoutBuilder set_layout;
        for (const DNXModel::Binding& binding : dispatch.bindings) {
            set_layout.add_binding_storage_buffer(1, vk::ShaderStageFlagBits::eCompute,
                                                  binding.binding);
        }
        PipelineLayoutBuilder layout(context);
        layout.add_descriptor_set_layout(set_layout.build_push_descriptor_layout(context));
        if (dispatch.push_constant_size > 0) {
            layout.add_push_constant(dispatch.push_constant_size,
                                     vk::ShaderStageFlagBits::eCompute);
        }
        pipeline = ComputePipeline::create(
            layout.build_pipeline_layout(),
            EntryPoint::create(context, dispatch.spirv, dispatch.spirv_size, dispatch.entry_point,
                               vk::ShaderStageFlagBits::eCompute),
            {}, {}, nullptr, dispatch.subgroup_size);
    }

    const vk::PhysicalDeviceLimits& limits = context->get_physical_device()->get_device_limits();
    for (uint32_t axis = 0; axis < group_count.size(); axis++) {
        const vk::DeviceSize count = network->get_size(dispatch.group_count[axis]);
        if (count > limits.maxComputeWorkGroupCount[axis]) {
            throw graph_errors::node_error{"the image is too large for the network"};
        }
        group_count[axis] = static_cast<uint32_t>(count);
    }
    push_constants.assign(dispatch.push_constant_size, 0);
    for (const DNXModel::PushConstant& constant : dispatch.push_constants) {
        const int64_t value = network->get_value(constant.value);
        std::memcpy(push_constants.data() + constant.offset, &value, constant.size);
    }

    const std::vector<DenoxNetwork::BufferUse>& uses = network->get_buffer_uses(index);
    binding_uses.clear();
    binding_infos.clear();
    for (const DNXModel::Binding& binding : dispatch.bindings) {
        const DNXModel::Tensor& tensor = network->get_model().get_tensors()[binding.tensor];
        if (tensor.data != nullptr) {
            binding_uses.push_back(DNXModel::NONE);
            binding_infos.push_back(network->get_weights(binding.tensor));
            continue;
        }
        const auto use = std::ranges::find(uses, tensor.buffer, &DenoxNetwork::BufferUse::buffer);
        binding_uses.push_back(static_cast<uint32_t>(std::distance(uses.begin(), use)));
        binding_infos.push_back(
            {{}, network->get_size(tensor.offset), network->get_size(tensor.size)});
        if (binding_infos.back().offset % limits.minStorageBufferOffsetAlignment != 0) {
            throw graph_errors::node_error{
                "the device does not support the tensor offsets at this extent"};
        }
    }
    return {};
}

DenoxDispatch::NodeStatusFlags DenoxDispatch::process(const NodeIO& io,
                                                      [[maybe_unused]] const NodeProcessInfo& info,
                                                      Submission& submission) {
    const DenoxNetworkHandle network = this->network.lock();
    if (!network) {
        return {};
    }
    const DNXModel::Dispatch& dispatch = get_dispatch(*network);

    std::vector<vk::WriteDescriptorSet> writes;
    writes.reserve(binding_uses.size());
    for (uint32_t i = 0; i < binding_uses.size(); i++) {
        if (const uint32_t use = binding_uses[i]; use != DNXModel::NONE) {
            const BufferHandle& buffer = con_out[use] ? io[con_out[use]] : io[con_in[use]];
            binding_infos[i].buffer = *buffer;
        }
        writes.push_back({{},
                          dispatch.bindings[i].binding,
                          0,
                          1,
                          vk::DescriptorType::eStorageBuffer,
                          nullptr,
                          &binding_infos[i]});
    }

    const CommandBufferHandle& cmd = submission.get_cmd();
    cmd->bind(pipeline);
    cmd->push_descriptor_set(pipeline, writes);
    if (!push_constants.empty()) {
        cmd->push_constant(pipeline, static_cast<const void*>(push_constants.data()));
    }
    cmd->dispatch(group_count[0], group_count[1], group_count[2]);
    return {};
}

DenoxDispatch::NodeStatusFlags DenoxDispatch::properties(Properties& config) {
    if (const DenoxNetworkHandle network = this->network.lock()) {
        const DNXModel::Dispatch& dispatch = get_dispatch(*network);
        config.output_text("{}, groups: {} x {} x {}, subgroup size: {}", dispatch.name,
                           group_count[0], group_count[1], group_count[2], dispatch.subgroup_size);
    }
    return {};
}

} // namespace merian
