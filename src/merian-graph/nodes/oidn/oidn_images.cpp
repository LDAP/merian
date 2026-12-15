#include "merian-graph/nodes/oidn/oidn_images.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/vk/pipeline/specialization_info_builder.hpp"

namespace merian {

namespace {

constexpr const char* ENCODE_MODULE = "merian-graph/nodes/oidn/oidn_encode.slang";
constexpr const char* DECODE_MODULE = "merian-graph/nodes/oidn/oidn_decode.slang";

DenoxTensorLayout tensor_layout(const DenoxNetwork& network,
                                const DNXModel::Tensor& tensor,
                                const uint32_t channels) {
    const DenoxTensorLayout layout = DenoxTensorLayout::create(network, tensor);
    if (layout.channels != channels) {
        throw graph_errors::node_error{
            fmt::format("{} has {} channels, expected {}", tensor.name, layout.channels, channels)};
    }
    return layout;
}

} // namespace

// --- OIDNImages ---

void OIDNImages::set_network(const DenoxNetworkHandle& network) {
    this->network = network;
}

void OIDNImages::create_kernel(const NodeIOLayout& io_layout,
                               const NodeIO& io,
                               const SlangCompositionHandle& composition) {
    const ContextHandle& context = io.get_context();
    auto spec_builder = SpecializationInfoBuilder();
    spec_builder.add_entry(LOCAL_SIZE, LOCAL_SIZE);
    spec_info.set(spec_builder.build());
    kernel.emplace(
        context, io.get_allocator(), context->get_shader_compile_context(),
        [composition] { return composition; }, spec_info);
    io_layout.register_event_listener(
        "/graph/reload_shaders", [this, compile_context = context->get_shader_compile_context()](
                                     const GraphEvent::Info&, const GraphEvent::Data& force) {
            kernel->reload(std::any_cast<bool>(force), compile_context);
        });
}

void OIDNImages::dispatch(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    const PipelineHandle pipeline = kernel->bind(io, info, submission);
    const CommandBufferHandle& cmd = submission.get_cmd();
    cmd->push_constant(pipeline, layout);
    cmd->dispatch(vk::Extent2D{layout.width, layout.height}, LOCAL_SIZE, LOCAL_SIZE);
}

// --- OIDNEncode ---

DeviceSupportInfo OIDNEncode::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DeviceSupportInfo::check(query_info, {"storageBuffer16BitAccess", "shaderFloat16"});
}

std::vector<InputConnectorDescriptor> OIDNEncode::describe_inputs() {
    return {
        {.name = "src", .connector = con_src, .access = ConnectorAccess::compute_read},
        {.name = "gbuffer", .connector = con_gbuffer, .access = ConnectorAccess::compute_read},
        {.name = "luminance", .connector = con_luminance, .access = ConnectorAccess::compute_read},
    };
}

std::vector<OutputConnectorDescriptor> OIDNEncode::describe_outputs(const NodeIOLayout& io_layout) {
    if (!network) {
        throw graph_errors::node_error{"no network"};
    }
    const vk::Extent3D extent = io_layout[con_src]->get_create_info_or_throw().extent;
    network->set_input_extents({{extent.width, extent.height}});
    layout = tensor_layout(*network, network->get_input(0), 9);
    con_tensor = ManagedVkBufferOut::create(
        network->get_buffer_create_info(network->get_model().get_inputs().front()));
    return {{.name = "tensor", .connector = con_tensor, .access = ConnectorAccess::compute_write}};
}

OIDNEncode::NodeStatusFlags
OIDNEncode::on_connected(const NodeIOLayout& io_layout,
                         const NodeIO& io,
                         [[maybe_unused]] const NodeConnectionInfo& info,
                         [[maybe_unused]] Submission& submission) {
    const auto composition = SlangComposition::create();
    composition->add_composition(io[con_gbuffer]->get_layout()->get_composition());
    composition->add_module_from_path(ENCODE_MODULE, true);
    create_kernel(io_layout, io, composition);
    return {};
}

OIDNEncode::NodeStatusFlags
OIDNEncode::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    dispatch(io, info, submission);
    return {};
}

// --- OIDNDecode ---

DeviceSupportInfo OIDNDecode::query_device_support(const DeviceSupportQueryInfo& query_info) {
    const auto composition = SlangComposition::create();
    composition->add_module_from_path(DECODE_MODULE, true);
    return SlangProgram::create(query_info.compile_context, composition)
        .get()
        ->query_device_support(query_info);
}

std::vector<InputConnectorDescriptor> OIDNDecode::describe_inputs() {
    return {
        {.name = "tensor", .connector = con_tensor, .access = ConnectorAccess::compute_read},
        {.name = "luminance", .connector = con_luminance, .access = ConnectorAccess::compute_read},
    };
}

std::vector<OutputConnectorDescriptor>
OIDNDecode::describe_outputs([[maybe_unused]] const NodeIOLayout& io_layout) {
    if (!network) {
        throw graph_errors::node_error{"no network"};
    }
    layout = tensor_layout(*network, network->get_output(0), 3);
    con_out =
        ManagedVkImageOut::create(vk::Format::eR16G16B16A16Sfloat, layout.width, layout.height);
    return {{.name = "out", .connector = con_out, .access = ConnectorAccess::compute_write}};
}

OIDNDecode::NodeStatusFlags
OIDNDecode::on_connected(const NodeIOLayout& io_layout,
                         const NodeIO& io,
                         [[maybe_unused]] const NodeConnectionInfo& info,
                         [[maybe_unused]] Submission& submission) {
    const auto composition = SlangComposition::create();
    composition->add_module_from_path(DECODE_MODULE, true);
    create_kernel(io_layout, io, composition);
    return {};
}

OIDNDecode::NodeStatusFlags
OIDNDecode::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    dispatch(io, info, submission);
    return {};
}

} // namespace merian
