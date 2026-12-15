#include "merian-graph/nodes/oidn/oidn_exposure.hpp"

#include "merian/vk/pipeline/specialization_info_builder.hpp"

namespace merian {

namespace {

constexpr const char* MODULE = "merian-graph/nodes/oidn/oidn_exposure.slang";
// in pixels
constexpr uint32_t BIN_SIZE = 16;

} // namespace

DeviceSupportInfo OIDNExposure::query_device_support(const DeviceSupportQueryInfo& query_info) {
    const auto composition = SlangComposition::create();
    composition->add_module_from_path(MODULE, true);
    return SlangProgram::create(query_info.compile_context, composition)
        .get()
        ->query_device_support(query_info);
}

std::vector<InputConnectorDescriptor> OIDNExposure::describe_inputs() {
    return {{.name = "src", .connector = con_src, .access = ConnectorAccess::compute_read}};
}

std::vector<OutputConnectorDescriptor>
OIDNExposure::describe_outputs([[maybe_unused]] const NodeIOLayout& io_layout) {
    con_luminance = ManagedVkBufferOut::create(vk::BufferCreateInfo(
        {}, 2 * sizeof(int32_t),
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst));
    return {{.name = "luminance",
             .connector = con_luminance,
             .access = ConnectorAccess::compute_read_write | ConnectorAccess::transfer_dst}};
}

OIDNExposure::NodeStatusFlags
OIDNExposure::on_connected(const NodeIOLayout& io_layout,
                           const NodeIO& io,
                           [[maybe_unused]] const NodeConnectionInfo& info,
                           [[maybe_unused]] Submission& submission) {
    const ShaderCompileContextHandle& compile_context =
        io.get_context()->get_shader_compile_context();
    auto spec_builder = SpecializationInfoBuilder();
    spec_builder.add_entry(LOCAL_SIZE, LOCAL_SIZE);
    spec_info.set(spec_builder.build());
    kernel.emplace(io.get_context(), io.get_allocator(), compile_context, MODULE, spec_info);
    io_layout.register_event_listener(
        "/graph/reload_shaders",
        [this, compile_context](const GraphEvent::Info&, const GraphEvent::Data& force) {
            kernel->reload(std::any_cast<bool>(force), compile_context);
        });
    return {};
}

OIDNExposure::NodeStatusFlags
OIDNExposure::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    const CommandBufferHandle& cmd = submission.get_cmd();
    const BufferHandle& luminance = io[con_luminance];

    cmd->barrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
                 luminance->buffer_barrier(vk::AccessFlagBits::eShaderRead |
                                               vk::AccessFlagBits::eShaderWrite,
                                           vk::AccessFlagBits::eTransferWrite));
    cmd->fill(luminance);
    cmd->barrier(vk::PipelineStageFlagBits::eTransfer, vk::PipelineStageFlagBits::eComputeShader,
                 luminance->buffer_barrier(vk::AccessFlagBits::eTransferWrite,
                                           vk::AccessFlagBits::eShaderRead |
                                               vk::AccessFlagBits::eShaderWrite));

    const vk::Extent3D extent = io[con_src]->get_extent();
    kernel->bind(io, info, submission);
    cmd->dispatch(extent, BIN_SIZE * LOCAL_SIZE, BIN_SIZE * LOCAL_SIZE);
    return {};
}

} // namespace merian
