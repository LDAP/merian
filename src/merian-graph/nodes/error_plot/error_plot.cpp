#include "merian-graph/nodes/error_plot/error_plot.hpp"

#include "merian/vk/pipeline/specialization_info_builder.hpp"
#include "merian/vk/utils/blits.hpp"
#include "merian/vk/utils/image_export.hpp"

#include "merian-graph/graph/errors.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>

namespace merian {

namespace {
constexpr const char* ERROR_TO_BUFFER_MODULE =
    "merian-graph/nodes/error_plot/error_to_buffer.slang";
constexpr const char* REDUCE_BUFFER_MODULE =
    "merian-graph/nodes/error_plot/error_reduce_buffer.slang";
} // namespace

ErrorPlot::ErrorPlot() = default;

ErrorPlot::~ErrorPlot() = default;

DeviceSupportInfo ErrorPlot::query_device_support(const DeviceSupportQueryInfo& query_info) {
    DeviceSupportInfo support{true};
    for (const char* module : {ERROR_TO_BUFFER_MODULE, REDUCE_BUFFER_MODULE}) {
        const auto composition = SlangComposition::create();
        composition->add_module_from_path(module, true);
        support = support & SlangProgram::create(query_info.compile_context, composition)
                                .get()
                                ->query_device_support(query_info);
    }
    return support;
}

void ErrorPlot::initialize(const ContextHandle& context, const ResourceAllocatorHandle& allocator) {
    this->compile_context = context->get_shader_compile_context();

    auto error_spec = SpecializationInfoBuilder();
    error_spec.add_entry(local_size_x, local_size_y);
    error_to_buffer_spec.set(error_spec.build());

    auto reduce_spec = SpecializationInfoBuilder();
    reduce_spec.add_entry(workgroup_size, 1u);
    reduce_buffer_spec.set(reduce_spec.build());

    error_to_buffer_kernel.emplace(context, allocator, compile_context, ERROR_TO_BUFFER_MODULE,
                                   error_to_buffer_spec);
    reduce_buffer_kernel.emplace(context, allocator, compile_context, REDUCE_BUFFER_MODULE,
                                 reduce_buffer_spec);

    ::ImGuiContext* const prev_imgui_ctx = ImGui::GetCurrentContext();
    imgui_ctx = std::make_shared<ImGuiContext>();
    imgui_renderer = std::make_shared<ImGuiRenderer>(context, allocator, imgui_ctx);
    imgui_backend = std::make_shared<ImGuiMerianBackend>(imgui_ctx);
    ImGuiContext::set_current(prev_imgui_ctx);
}

std::vector<InputConnectorDescriptor> ErrorPlot::describe_inputs() {
    return {{"reference", con_reference,
             ConnectorAccess::compute_read | ConnectorAccess::transfer_src, 0, true},
            {"input", con_input, ConnectorAccess::compute_read | ConnectorAccess::transfer_src}};
}

std::vector<OutputConnectorDescriptor> ErrorPlot::describe_outputs(const NodeIOLayout& io_layout) {
    const vk::ImageCreateInfo input_info = io_layout[con_input]->get_create_info_or_throw();
    if (io_layout.is_connected(con_reference)) {
        const vk::ImageCreateInfo reference_info =
            io_layout[con_reference]->get_create_info_or_throw();
        if (reference_info.extent != input_info.extent) {
            throw graph_errors::node_error{"reference and input image extents mismatch"};
        }
    }
    const vk::Extent3D extent = input_info.extent;

    const auto group_count_x = (extent.width + local_size_x - 1) / local_size_x;
    const auto group_count_y = (extent.height + local_size_y - 1) / local_size_y;
    const std::size_t buffer_size = group_count_x * group_count_y;

    con_error = ManagedVkBufferOut::create(vk::BufferCreateInfo(
        {}, buffer_size * sizeof(float4),
        vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferSrc |
            vk::BufferUsageFlagBits::eTransferDst));

    // blit target for the split view and color attachment for the overlay
    const vk::ImageCreateInfo out_info{
        {},
        vk::ImageType::e2D,
        input_info.format,
        extent,
        1,
        1,
        vk::SampleCountFlagBits::e1,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eTransferDst | vk::ImageUsageFlagBits::eColorAttachment,
        vk::SharingMode::eExclusive,
        {},
        {},
        vk::ImageLayout::eUndefined,
    };
    con_out = ManagedVkImageOut::create(out_info);

    return {{"out", con_out, ConnectorAccess::transfer_dst | ConnectorAccess::color_attachment},
            {"error", con_error,
             ConnectorAccess::compute_read_write | ConnectorAccess::transfer_src |
                 ConnectorAccess::transfer_dst}};
}

ErrorPlot::NodeStatusFlags ErrorPlot::on_connected(const NodeIOLayout& io_layout,
                                                   const NodeIO& io,
                                                   const NodeConnectionInfo& info,
                                                   [[maybe_unused]] Submission& submission) {
    io_layout.register_event_listener(
        "/graph/reload_shaders", [this](const GraphEvent::Info&, const GraphEvent::Data& force) {
            for (auto* kernel : {&error_to_buffer_kernel, &reduce_buffer_kernel}) {
                (*kernel)->reload(std::any_cast<bool>(force), compile_context);
            }
        });

    readback_buffers.resize(info.iterations_in_flight);
    for (BufferHandle& buffer : readback_buffers) {
        if (!buffer) {
            buffer = io.get_allocator()->create_buffer(
                sizeof(float4), vk::BufferUsageFlagBits::eTransferDst,
                MemoryMappingType::HOST_ACCESS_RANDOM, "error_plot readback");
        }
    }

    return {};
}

[[nodiscard]] ErrorPlot::NodeStatusFlags
ErrorPlot::process(const NodeIO& io, const NodeProcessInfo& info, Submission& submission) {
    const CommandBufferHandle& cmd = submission.get_cmd();
    load_reference(io, submission);
    if (snapshot_requested) {
        snapshot_requested = false;
        take_snapshot(io, submission);
    }
    if (!reference_texture && !io.is_connected(con_reference)) {
        record_output(io, info, submission); // nothing to compare against yet, still pass through
        if (io.is_connected(con_error)) {
            cmd->fill(io[con_error]);
        }
        return {};
    }

    // 1. pull the finished async readbacks into the plot history (graph thread only)
    std::vector<Readback> finished;
    {
        const std::scoped_lock lock(result_mutex);
        finished.swap(readbacks);
    }
    for (const Readback& readback : finished) {
        if (readback.generation != generation) {
            continue;
        }
        current_sum = readback.sum;
        const float4 e = metric_error();
        const float value = (e.x + e.y + e.z) / 3.0f;
        history.push_back(value);
        while (history.size() > history_size) {
            history.pop_front();
        }
        if (!csv_path.empty()) {
            if (!csv_stream.is_open()) {
                csv_stream.open(csv_path, std::ios::trunc);
                csv_stream << "samples,error\n";
            }
            csv_stream << readback.sample << ',' << value << '\n';
        }
    }

    const vk::Extent3D extent = io[con_input]->get_extent();
    const auto group_count_x = (extent.width + local_size_x - 1) / local_size_x;
    const auto group_count_y = (extent.height + local_size_y - 1) / local_size_y;

    {
        auto cursor = error_to_buffer_kernel->globals_cursor();
        if (auto c = cursor.find("ref_image"); c.is_valid()) {
            if (reference_texture) {
                c = reference_texture;
            } else {
                c = io[con_reference].get_texture(0);
            }
        }
    }

    pc.divisor = extent.width * extent.height;
    pc.squared = metric == ErrorMetric::MAE ? 0u : 1u;
    pc.relative = metric == ErrorMetric::RelMSE ? 1u : 0u;
    pc.epsilon = relative_epsilon;

    // 2. per-pixel error into the reduction buffer
    {
        MERIAN_PROFILE_SCOPE_GPU(info.get_profiler(), cmd, "error to buffer");
        const auto pipe = error_to_buffer_kernel->bind(io, info, submission);
        cmd->push_constant(pipe, pc);
        cmd->dispatch(group_count_x, group_count_y, 1);
    }

    // 3. reduce to a single element
    pc.size = group_count_x * group_count_y;
    pc.offset = 1;
    pc.count = group_count_x * group_count_y;
    PipelineHandle reduce_pipe;
    while (pc.count > 1) {
        MERIAN_PROFILE_SCOPE_GPU(info.get_profiler(), cmd,
                                 fmt::format("reduce {} elements", pc.count));
        cmd->barrier(vk::PipelineStageFlagBits::eComputeShader,
                     vk::PipelineStageFlagBits::eComputeShader,
                     io[con_error]->buffer_barrier(
                         vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite,
                         vk::AccessFlagBits::eShaderRead | vk::AccessFlagBits::eShaderWrite));
        if (!reduce_pipe) {
            reduce_pipe = reduce_buffer_kernel->bind(io, info, submission);
        }
        cmd->push_constant(reduce_pipe, pc);
        cmd->dispatch((pc.count + workgroup_size - 1) / workgroup_size, 1, 1);

        pc.count = (pc.count + workgroup_size - 1) / workgroup_size;
        pc.offset *= workgroup_size;
    }

    // 4. non-blocking readback of the reduced value (must not stall the graph)
    const BufferHandle readback = readback_buffers[info.get_in_flight_index()];
    cmd->barrier(vk::PipelineStageFlagBits::eComputeShader, vk::PipelineStageFlagBits::eTransfer,
                 io[con_error]->buffer_barrier(vk::AccessFlagBits::eShaderWrite,
                                               vk::AccessFlagBits::eTransferRead));
    cmd->copy(static_cast<const BufferHandle&>(io[con_error]), readback);
    submission.sync_to_cpu(
        [this, readback, generation = generation, sample = info.get_iteration() + 1]() {
            const float4 value = *readback->get_memory()->map_as<float4>();
            readback->get_memory()->unmap();
            const std::scoped_lock lock(result_mutex);
            readbacks.push_back({generation, sample, value});
        });

    record_output(io, info, submission);
    return {};
}

void ErrorPlot::record_output(const NodeIO& io,
                              const NodeProcessInfo& info,
                              Submission& submission) {
    const CommandBufferHandle& cmd = submission.get_cmd();

    // 5. split view: input fills the output, the reference the metric uses overwrites the left
    // half
    const ImageHandle reference_img = reference_texture ? reference_texture->get_image()
                                      : io.is_connected(con_reference)
                                          ? io[con_reference].get_image()
                                          : io[con_input].get_image();
    const ImageHandle input_img = io[con_input];
    const ImageHandle out_img = io[con_out];
    {
        MERIAN_PROFILE_SCOPE_GPU(info.get_profiler(), cmd, "split view");
        cmd->barrier(reference_img->barrier2(vk::ImageLayout::eGeneral));
        cmd->barrier(input_img->barrier2(vk::ImageLayout::eGeneral));

        cmd_blit_fit(cmd, input_img, vk::ImageLayout::eGeneral, input_img->get_extent(), out_img,
                     vk::ImageLayout::eGeneral, out_img->get_extent());
        // the second blit overwrites the left half of the first (WAW)
        cmd->barrier(out_img->barrier2(
            vk::ImageLayout::eGeneral, vk::AccessFlagBits2::eTransferWrite,
            vk::AccessFlagBits2::eTransferWrite, vk::PipelineStageFlagBits2::eTransfer,
            vk::PipelineStageFlagBits2::eTransfer));

        vk::Extent3D reference_extent = reference_img->get_extent();
        reference_extent.width /= 2;
        vk::Extent3D out_half = out_img->get_extent();
        out_half.width /= 2;
        cmd_blit_fit(cmd, reference_img, vk::ImageLayout::eGeneral, reference_extent, out_img,
                     vk::ImageLayout::eGeneral, out_half, std::nullopt);
    }

    // 6. overlay the plot, labels and values onto the split view
    {
        MERIAN_PROFILE_SCOPE_GPU(info.get_profiler(), cmd, "overlay");
        const vk::Extent3D out_extent = out_img->get_extent();
        imgui_ctx->get_io().DisplaySize =
            ImVec2(static_cast<float>(out_extent.width), static_cast<float>(out_extent.height));
        imgui_backend->new_frame(static_cast<float>(frametime.seconds()));
        frametime.reset();
        imgui_ctx->with_context([&] { draw_overlay(out_extent.width, out_extent.height); });
        imgui_renderer->render(cmd, io[con_out].get_texture(0)->get_view());
    }
}

void ErrorPlot::reset_history() {
    history.clear();
    generation++;
    csv_stream.close();
}

void ErrorPlot::load_reference(const NodeIO& io, Submission& submission) {
    if (!reference_dirty) {
        return;
    }
    reference_dirty = false;
    reference_owned = false;
    reference_is_snapshot = false;

    const FileLoaderHandle& file_loader = io.get_allocator()->get_context()->get_file_loader();
    reference_texture =
        reference_path.empty()
            ? nullptr
            : image_load_texture(io.get_allocator(), submission,
                                 file_loader->find_file(reference_path).value_or(reference_path),
                                 vk::ImageUsageFlagBits::eTransferSrc);
    if (!reference_texture) {
        return;
    }
    const vk::Extent3D reference_extent = reference_texture->get_image()->get_extent();
    const vk::Extent3D input_extent = io[con_input]->get_extent();
    if (reference_extent != input_extent) {
        SPDLOG_ERROR("error plot: reference {} is {}x{}, the input {}x{}", reference_path,
                     reference_extent.width, reference_extent.height, input_extent.width,
                     input_extent.height);
        reference_texture = nullptr;
        return;
    }
    reference_owned = true;
    reset_history();
}

void ErrorPlot::take_snapshot(const NodeIO& io, Submission& submission) {
    const CommandBufferHandle& cmd = submission.get_cmd();
    const ImageHandle source = io[con_input].get_image();
    const vk::ImageCreateInfo info{
        {},
        vk::ImageType::e2D,
        source->get_format(),
        source->get_extent(),
        1,
        1,
        vk::SampleCountFlagBits::e1,
        vk::ImageTiling::eOptimal,
        vk::ImageUsageFlagBits::eSampled | vk::ImageUsageFlagBits::eTransferDst |
            vk::ImageUsageFlagBits::eTransferSrc,
        vk::SharingMode::eExclusive,
        {},
        {},
        vk::ImageLayout::eUndefined,
    };
    const ResourceAllocatorHandle& allocator = io.get_allocator();
    const ImageHandle image =
        allocator->create_image(info, MemoryMappingType::NONE, "error_plot snapshot");

    cmd->barrier(image->barrier2(vk::ImageLayout::eTransferDstOptimal, true));
    cmd_blit_stretch(cmd, source, source->get_current_layout(), source->get_extent(), image,
                     vk::ImageLayout::eTransferDstOptimal, image->get_extent());
    cmd->barrier(image->barrier2(vk::ImageLayout::eShaderReadOnlyOptimal));
    reference_texture = allocator->create_texture(image, "error_plot reference");
    reference_owned = true;
    reference_is_snapshot = true;
    reference_path.clear();
    reset_history();
}

float4 ErrorPlot::metric_error() const {
    if (metric == ErrorMetric::RMSE) {
        return {std::sqrt(std::max(current_sum.x, 0.0f)), std::sqrt(std::max(current_sum.y, 0.0f)),
                std::sqrt(std::max(current_sum.z, 0.0f)), std::sqrt(std::max(current_sum.w, 0.0f))};
    }
    return current_sum;
}

void ErrorPlot::draw_overlay(const uint32_t width, const uint32_t height) const {
    ImDrawList* dl = ImGui::GetBackgroundDrawList();

    const ImU32 col_text = IM_COL32(255, 255, 255, 255);
    const ImU32 col_shadow = IM_COL32(0, 0, 0, 200);
    const ImU32 col_line = IM_COL32(80, 200, 255, 255);
    const ImU32 col_panel = IM_COL32(0, 0, 0, 110);
    const ImU32 col_border = IM_COL32(255, 255, 255, 60);

    const float margin = 8.0f;
    const float line_height = ImGui::GetTextLineHeightWithSpacing();
    const auto text = [&](const ImVec2& p, const std::string& s) {
        dl->AddText({p.x + 1, p.y + 1}, col_shadow, s.c_str());
        dl->AddText(p, col_text, s.c_str());
    };

    text({margin, margin}, "Reference");
    const char* input_label = "Input";
    const ImVec2 input_size = ImGui::CalcTextSize(input_label);
    text({static_cast<float>(width) - margin - input_size.x, margin}, input_label);

    const float4 e = metric_error();
    text({margin, margin + line_height},
         fmt::format("{}: {:.6f}", enum_to_string(metric), (e.x + e.y + e.z) / 3.0f));
    text({margin, margin + (2 * line_height)},
         fmt::format("R {:.5f}  G {:.5f}  B {:.5f}", e.x, e.y, e.z));

    // plot panel along the bottom
    const ImVec2 p0{margin, static_cast<float>(height) * 0.6f};
    const ImVec2 p1{static_cast<float>(width) - margin, static_cast<float>(height) - margin};
    dl->AddRectFilled(p0, p1, col_panel, 3.0f);
    dl->AddRect(p0, p1, col_border, 3.0f);

    if (history.size() < 2) {
        return;
    }

    const auto y_transform = [&](const float v) {
        return log_y_axis ? std::log10(std::max(v, 1e-9f)) : v;
    };

    float v_min;
    float v_max;
    if (auto_scale) {
        const auto [mn, mx] = std::minmax_element(history.begin(), history.end());
        v_min = *mn;
        v_max = *mx;
    } else {
        v_min = scale_min;
        v_max = scale_max;
    }
    const float t_min = y_transform(v_min);
    const float t_range = std::max(y_transform(v_max) - t_min, 1e-9f);

    const float plot_w = p1.x - p0.x;
    const float plot_h = p1.y - p0.y;
    const std::size_t n = history.size();
    const float log_den = std::max(std::log10(static_cast<float>(n)), 1e-9f);

    std::vector<ImVec2> points;
    points.reserve(n);
    for (std::size_t i = 0; i < n; i++) {
        const float tx = log_x_axis ? std::log10(static_cast<float>(i + 1)) / log_den
                                    : static_cast<float>(i) / static_cast<float>(n - 1);
        const float ty = (y_transform(history[i]) - t_min) / t_range;
        points.push_back({p0.x + (tx * plot_w), p1.y - (ty * plot_h)});
    }
    dl->AddPolyline(points.data(), static_cast<int>(points.size()), col_line, ImDrawFlags_None,
                    1.5f);

    text({p0.x + 2, p0.y + 2}, fmt::format("{:.4g}", v_max));
    text({p0.x + 2, p1.y - ImGui::GetTextLineHeight() - 2}, fmt::format("{:.4g}", v_min));
}

ErrorPlot::NodeStatusFlags ErrorPlot::properties(Properties& config) {
    config.config_enum("metric", metric, Properties::OptionsStyle::COMBO,
                       "Error metric computed against the reference.");

    if (config.config_uint("history", history_size, "Number of samples shown in the plot.")) {
        history_size = std::max(history_size, 2u);
        while (history.size() > history_size) {
            history.pop_front();
        }
    }
    if (config.config_bool("reset history")) {
        reset_history();
    }
    if (metric == ErrorMetric::RelMSE) {
        config.config_float("relative floor", relative_epsilon,
                            "Added to the reference's square before dividing. Pixels that are "
                            "legitimately black would otherwise dominate.",
                            0.001f);
    }

    config.st_separate("Reference");
    config.output_text(reference_is_snapshot ? "snapshot of this session"
                       : reference_owned     ? "loaded from file"
                                             : "the connected input");
    if (config.config_path("reference image", reference_path,
                           "Any format the image loader reads. Empty falls back to the "
                           "connected reference.")) {
        reference_dirty = true;
    }
    if (config.config_bool("snapshot the input",
                           "Freezes the current input as the reference and restarts the plot.")) {
        snapshot_requested = true;
    }
    if (config.config_text("convergence csv", csv_path, false,
                           "Appends samples,error once per sample while set.")) {
        csv_stream.close();
    }

    config.st_separate("Axes");
    config.config_bool("logarithmic x-axis", log_x_axis, "Distribute samples on a log10 x-axis.");
    config.config_bool("logarithmic y-axis", log_y_axis, "Plot values on a log10 y-axis.");

    config.config_bool("auto scale", auto_scale, "Fit the y-axis range to the data.");
    if (!auto_scale) {
        config.config_float("min", scale_min, "Lower y-axis bound.", 0.001f);
        config.config_float("max", scale_max, "Upper y-axis bound.", 0.001f);
    }

    const float4 e = metric_error();
    config.output_text(fmt::format("{}: {:.6f}\nR {:.5f}  G {:.5f}  B {:.5f}",
                                   enum_to_string(metric), (e.x + e.y + e.z) / 3.0f, e.x, e.y,
                                   e.z));

    return {};
}

} // namespace merian
