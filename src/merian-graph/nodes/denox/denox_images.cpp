#include "merian-graph/nodes/denox/denox_images.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/vk/pipeline/specialization_info_builder.hpp"

namespace merian {

// --- DenoxTensorLayout ---

DenoxTensorLayout DenoxTensorLayout::create(const DenoxNetwork& network,
                                            const DNXModel::Tensor& tensor) {
    if (tensor.layout != DNXModel::Layout::HWC || !tensor.half) {
        throw graph_errors::node_error{
            fmt::format("{} is no half precision HWC tensor", tensor.name)};
    }
    return {
        .width = static_cast<uint32_t>(network.get_size(tensor.width)),
        .height = static_cast<uint32_t>(network.get_size(tensor.height)),
        .channels = static_cast<uint32_t>(network.get_size(tensor.channels)),
        .offset = static_cast<uint32_t>(network.get_size(tensor.offset) / sizeof(uint16_t)),
    };
}

// --- DenoxImages ---

DenoxImages::DenoxImages(const std::string& shader) : shader(shader) {}

DeviceSupportInfo DenoxImages::query_device_support(const DeviceSupportQueryInfo& query_info) {
    const auto composition = SlangComposition::create();
    composition->add_module_from_path(shader, true);
    return SlangProgram::create(query_info.compile_context, composition)
        .get()
        ->query_device_support(query_info);
}

DenoxImages::NodeStatusFlags
DenoxImages::on_connected(const NodeIOLayout& io_layout,
                          const NodeIO& io,
                          [[maybe_unused]] const NodeConnectionInfo& info,
                          [[maybe_unused]] Submission& submission) {
    const ContextHandle& context = io.get_context();
    if (kernels.empty()) {
        auto spec_builder = SpecializationInfoBuilder();
        spec_builder.add_entry(LOCAL_SIZE, LOCAL_SIZE);
        spec_info.set(spec_builder.build());
    }
    while (kernels.size() < layouts.size()) {
        kernels.push_back(std::make_unique<ComputeKernel>(
            context, io.get_allocator(), context->get_shader_compile_context(), shader, spec_info));
    }
    io_layout.register_event_listener(
        "/graph/reload_shaders", [this, compile_context = context->get_shader_compile_context()](
                                     const GraphEvent::Info&, const GraphEvent::Data& force) {
            for (const std::unique_ptr<ComputeKernel>& kernel : kernels) {
                kernel->reload(std::any_cast<bool>(force), compile_context);
            }
        });
    return {};
}

void DenoxImages::set_network(const DenoxNetworkHandle& network) {
    this->network = network;
}

void DenoxImages::dispatch(const NodeIO& io,
                           const NodeProcessInfo& info,
                           Submission& submission,
                           const uint32_t index,
                           const TextureHandle& image,
                           const BufferHandle& tensor) {
    ComputeKernel& kernel = *kernels[index];
    const DenoxTensorLayout& layout = layouts[index];
    ShaderCursor cursor = kernel.globals_cursor();
    cursor["image"].write(image);
    cursor["tensor"].write(tensor);
    const PipelineHandle pipeline = kernel.bind(io, info, submission);
    const CommandBufferHandle& cmd = submission.get_cmd();
    cmd->push_constant(pipeline, layout);
    cmd->dispatch(vk::Extent2D{layout.width, layout.height}, LOCAL_SIZE, LOCAL_SIZE);
}

// --- DenoxInputImages ---

DenoxInputImages::DenoxInputImages()
    : DenoxImages("merian-graph/nodes/denox/image_to_tensor.slang") {}

std::vector<InputConnectorDescriptor> DenoxInputImages::describe_inputs() {
    con_images.clear();
    if (!network) {
        return {};
    }
    std::vector<InputConnectorDescriptor> inputs;
    for (uint32_t i = 0; i < network->get_model().get_inputs().size(); i++) {
        con_images.push_back(VkSampledImageIn::create());
        inputs.push_back({.name = fmt::format("image_{}", i),
                          .connector = con_images.back(),
                          .access = ConnectorAccess::compute_read});
    }
    return inputs;
}

std::vector<OutputConnectorDescriptor>
DenoxInputImages::describe_outputs(const NodeIOLayout& io_layout) {
    con_tensors.clear();
    layouts.clear();
    if (!network) {
        return {};
    }
    std::vector<vk::Extent2D> extents;
    for (const VkSampledImageInHandle& con_image : con_images) {
        const vk::Extent3D extent = io_layout[con_image]->get_create_info_or_throw().extent;
        extents.emplace_back(extent.width, extent.height);
    }
    std::vector<OutputConnectorDescriptor> outputs;
    network->set_input_extents(extents);
    for (uint32_t i = 0; i < con_images.size(); i++) {
        layouts.push_back(DenoxTensorLayout::create(*network, network->get_input(i)));
        if (layouts.back().channels > 4) {
            throw graph_errors::node_error{fmt::format("input {} has {} channels, an image has 4",
                                                       network->get_input(i).name,
                                                       layouts.back().channels)};
        }
        con_tensors.push_back(ManagedVkBufferOut::create(
            network->get_buffer_create_info(network->get_model().get_inputs()[i])));
        outputs.push_back({.name = fmt::format("tensor_{}", i),
                           .connector = con_tensors.back(),
                           .access = ConnectorAccess::compute_write});
    }
    return outputs;
}

DenoxInputImages::NodeStatusFlags
DenoxInputImages::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    for (uint32_t i = 0; i < con_images.size(); i++) {
        dispatch(io, info, submission, i, io[con_images[i]].get_texture(), io[con_tensors[i]]);
    }
    return {};
}

// --- DenoxOutputImages ---

DenoxOutputImages::DenoxOutputImages()
    : DenoxImages("merian-graph/nodes/denox/tensor_to_image.slang") {}

std::vector<InputConnectorDescriptor> DenoxOutputImages::describe_inputs() {
    con_tensors.clear();
    if (!network) {
        return {};
    }
    std::vector<InputConnectorDescriptor> inputs;
    for (uint32_t i = 0; i < network->get_model().get_outputs().size(); i++) {
        con_tensors.push_back(VkBufferIn::create());
        inputs.push_back({.name = fmt::format("tensor_{}", i),
                          .connector = con_tensors.back(),
                          .access = ConnectorAccess::compute_read});
    }
    return inputs;
}

std::vector<OutputConnectorDescriptor>
DenoxOutputImages::describe_outputs([[maybe_unused]] const NodeIOLayout& io_layout) {
    con_images.clear();
    layouts.clear();
    if (!network) {
        return {};
    }
    std::vector<OutputConnectorDescriptor> outputs;
    for (uint32_t i = 0; i < con_tensors.size(); i++) {
        layouts.push_back(DenoxTensorLayout::create(*network, network->get_output(i)));
        if (layouts.back().channels > 4) {
            throw graph_errors::node_error{fmt::format("output {} has {} channels, an image has 4",
                                                       network->get_output(i).name,
                                                       layouts.back().channels)};
        }
        con_images.push_back(ManagedVkImageOut::create(
            vk::Format::eR16G16B16A16Sfloat, layouts.back().width, layouts.back().height));
        outputs.push_back({.name = fmt::format("image_{}", i),
                           .connector = con_images.back(),
                           .access = ConnectorAccess::compute_write});
    }
    return outputs;
}

DenoxOutputImages::NodeStatusFlags
DenoxOutputImages::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    for (uint32_t i = 0; i < con_images.size(); i++) {
        dispatch(io, info, submission, i, io[con_images[i]].get_texture(), io[con_tensors[i]]);
    }
    return {};
}

} // namespace merian
