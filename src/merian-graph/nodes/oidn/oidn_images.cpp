#include "merian-graph/nodes/oidn/oidn_images.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian-graph/nodes/oidn/oidn_weights.hpp"
#include "merian/vk/pipeline/specialization_info_builder.hpp"

namespace merian {

namespace {

constexpr const char* ENCODE_MODULE = "merian-graph/nodes/oidn/oidn_encode.slang";
constexpr const char* DECODE_MODULE = "merian-graph/nodes/oidn/oidn_decode.slang";

} // namespace

// --- OIDNImages ---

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

// --- OIDNEncode ---

DeviceSupportInfo OIDNEncode::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DeviceSupportInfo::check(query_info, {"storageBuffer16BitAccess", "shaderFloat16"});
}

std::vector<InputConnectorDescriptor> OIDNEncode::describe_inputs() {
    return {
        {.name = "src", .connector = con_src, .access = ConnectorAccess::compute_read},
        {.name = "gbuffer", .connector = con_gbuffer, .access = ConnectorAccess::compute_read},
        {.name = "luminance", .connector = con_luminance, .access = ConnectorAccess::compute_read},
        {.name = "prev_color",
         .connector = con_prev_color,
         .access = ConnectorAccess::compute_read,
         .delay = 1,
         .auto_connect = AutoConnect::output("color")},
        {.name = "prev_features",
         .connector = con_prev_features,
         .access = ConnectorAccess::compute_read,
         .delay = 1,
         .auto_connect = AutoConnect::output("features")},
    };
}

std::vector<OutputConnectorDescriptor> OIDNEncode::describe_outputs(const NodeIOLayout& io_layout) {
    const vk::Extent3D extent = io_layout[con_src]->get_create_info_or_throw().extent;
    const TensorInfo tensor{.width = extent.width, .height = extent.height, .channels = 9};
    layout = {.width = tensor.width, .height = tensor.height, .channels = tensor.channels};
    con_tensor = TensorOut::create(
        {tensor}, {{}, tensor.get_size(), vk::BufferUsageFlagBits::eStorageBuffer});
    con_color = ManagedVkImageOut::create(vk::Format::eR32G32B32A32Sfloat, extent);
    con_features = ManagedVkImageOut::create(vk::Format::eR32G32B32A32Uint, extent);
    events.register_listeners(io_layout);
    return {
        {.name = "tensor", .connector = con_tensor, .access = ConnectorAccess::compute_write},
        {.name = "color", .connector = con_color, .access = ConnectorAccess::compute_write},
        {.name = "features", .connector = con_features, .access = ConnectorAccess::compute_write},
    };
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
    if (info.get_iteration() == 0 || !accumulate) {
        history_length = 0;
    }
    history_length++;
    dispatch(
        io, info, submission,
        PushConstant{.layout = layout, .frame_weight = 1.f / static_cast<float>(history_length)});
    return {};
}

OIDNEncode::NodeStatusFlags OIDNEncode::properties(Properties& config) {
    config.config_bool("accumulate", accumulate,
                       "Average the frames since the last clear; off if the source is "
                       "accumulated already.");
    if (config.config_bool("clear")) {
        history_length = 0;
    }
    return events.properties(config) ? NodeStatusFlags{NEEDS_RECONNECT} : NodeStatusFlags{};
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

std::vector<OutputConnectorDescriptor> OIDNDecode::describe_outputs(const NodeIOLayout& io_layout) {
    const TensorInfo& tensor = io_layout[con_tensor]->get_tensor(OIDN_OUTPUT);
    if (tensor.format != TensorFormat::HWC || tensor.type != TensorType::F16 ||
        tensor.channels != 3) {
        throw graph_errors::node_error{
            fmt::format("receives {}, expected f16 HWC with 3 channels", tensor.get_description())};
    }
    layout = {.width = tensor.width,
              .height = tensor.height,
              .channels = tensor.channels,
              .offset = static_cast<uint32_t>(tensor.offset / sizeof(uint16_t))};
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
    dispatch(io, info, submission, layout);
    return {};
}

} // namespace merian
