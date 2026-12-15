#include "merian-graph/graph/node_registry.hpp"

#include "merian-graph/plugin/node_plugin.hpp"
#include "merian/plugin/plugins.hpp"

#include <fmt/ranges.h>
#include <spdlog/spdlog.h>

#include "merian-graph/nodes/ab_compare/ab_compare.hpp"
#include "merian-graph/nodes/accumulate/accumulate.hpp"
#include "merian-graph/nodes/bloom/bloom.hpp"
#include "merian-graph/nodes/color_image/color_output.hpp"
#include "merian-graph/nodes/denox/denox.hpp"
#include "merian-graph/nodes/denox/denox_dispatch.hpp"
#include "merian-graph/nodes/dlss/dlss_node.hpp"
#include "merian-graph/nodes/error_plot/error_plot.hpp"
#include "merian-graph/nodes/exposure/exposure.hpp"
#include "merian-graph/nodes/fxaa/fxaa.hpp"
#include "merian-graph/nodes/gbuffer_debug/gbuffer_debug.hpp"
#include "merian-graph/nodes/gbuffer_rt/gbuffer.hpp"
#include "merian-graph/nodes/guiding/mcpg/mcpg_guiding_node.hpp"
#include "merian-graph/nodes/guiding/mcpg_distance/mcpg_distance_guiding_node.hpp"
#include "merian-graph/nodes/guiding/ssmm/ssmm_guiding_node.hpp"
#include "merian-graph/nodes/host_sink/host_buffer_sink.hpp"
#include "merian-graph/nodes/host_sink/host_image_sink.hpp"
#include "merian-graph/nodes/host_source/host_buffer_source.hpp"
#include "merian-graph/nodes/host_source/host_image_source.hpp"
#include "merian-graph/nodes/image_sink/image_sink.hpp"
#include "merian-graph/nodes/image_source/hdr_image_source.hpp"
#include "merian-graph/nodes/image_source/ldr_image_source.hpp"
#include "merian-graph/nodes/imgui/imgui_node.hpp"
#include "merian-graph/nodes/mean/mean.hpp"
#include "merian-graph/nodes/median_approx/median.hpp"
#include "merian-graph/nodes/oidn/oidn.hpp"
#include "merian-graph/nodes/path_debug/path_debug.hpp"
#include "merian-graph/nodes/reduce/reduce.hpp"
#include "merian-graph/nodes/render_pt/render_pt.hpp"
#include "merian-graph/nodes/render_restir_di/render_restir_di.hpp"
#include "merian-graph/nodes/render_restir_pt/render_restir_pt.hpp"
#include "merian-graph/nodes/scene_file/fbx_scene_node.hpp"
#include "merian-graph/nodes/scene_file/gltf_scene_node.hpp"
#include "merian-graph/nodes/scene_file/pbrt_scene_node.hpp"
#include "merian-graph/nodes/shadertoy/shadertoy.hpp"
#include "merian-graph/nodes/svgf/svgf.hpp"
#include "merian-graph/nodes/swapchain_blit/swapchain_blit.hpp"
#include "merian-graph/nodes/taa/taa.hpp"
#include "merian-graph/nodes/tonemap/tonemap.hpp"
#include "merian-graph/nodes/video_sink/video_sink.hpp"
#include "merian-graph/nodes/video_source/video_source.hpp"
#include "merian-graph/nodes/vkdt_filmcurv/vkdt_filmcurv.hpp"
#include "merian-graph/nodes/window/window_node.hpp"

namespace merian {

NodeRegistry& NodeRegistry::get_instance() {
    static NodeRegistry instance;
    return instance;
}

void NodeRegistry::load_from_plugins() {
    static bool loaded = false;
    if (loaded) {
        return;
    }
    loaded = true;

    load_plugins("merian_register_nodes", "merian_node_plugin_abi_version",
                 MERIAN_NODE_PLUGIN_ABI_VERSION, "node",
                 [this](const PluginHandle& plugin, void* register_sym) {
                     plugins.emplace_back(plugin);
                     reinterpret_cast<merian_register_nodes_fn>(register_sym)(*this);
                 });
}

NodeRegistry::NodeRegistry() {
    register_node_type<ABSplit>("AB Split", "Compare two inputs in a split-view.");
    register_node_type<ABSideBySide>("AB Side By Side",
                                     "Compare two inputs in a side by side view.");
    register_node_type<Accumulate>("Accumulate", "Accumulate values across multiple iterations.");
    register_node_type<Bloom>("Bloom", "Glare around bright light sources, energy conserving.");
    register_node_type<ColorImage>("Color",
                                   "Outputs a image filled cleared with the selected color.");
    register_node_type<DenoxNode>("Denox",
                                  "Runs a neural network (ONNX), compiled for the GPU by denox.");
    register_node_type<DenoxDispatch>("Denox Dispatch", "One dispatch of a neural network.", false);
    register_node_type<DenoxInputImages>("Denox Input", "Converts images to tensors.", false);
    register_node_type<DenoxOutputImages>("Denox Output", "Converts tensors to images.", false);
    register_node_type<OIDN>("OIDN", "Denoises with the neural networks of Open Image Denoise.");
    register_node_type<OIDNExposure>("OIDN Exposure", "Measures the exposure for OIDN.", false);
    register_node_type<OIDNEncode>("OIDN Encode", "Converts images to the input of OIDN.", false);
    register_node_type<OIDNDecode>("OIDN Decode", "Converts the output of OIDN to an image.",
                                   false);
    register_node_type<DLSSNode>(
        "DLSS", "Antialias and upscale with NVIDIA DLSS, optionally denoising with Ray "
                "Reconstruction.");
    register_node_type<ErrorPlot>(
        "Error Plot", "Computes MSE/RMSE/MAE of an input image against a reference and shows a "
                      "split view with an error-over-time plot.");
    register_node_type<AutoExposure>(
        "Exposure", "Exposure with camera-like controls. Includes a robust auto-exposure mode");
    register_node_type<FXAA>("FXAA",
                             "Fast approximate anti-aliasing (FXAA) is a screen-space "
                             "anti-aliasing algorithm created by Timothy Lottes at NVIDIA.");
    register_node_type<GBufferDebugNode>(
        "GBuffer Debug", "Visualize GBuffer fields (normal, depth, hit info, motion vectors).");
    register_node_type<GBufferRTNode>(
        "GBuffer (Raytraced)", "Creates a GBuffer for the Merian scene format using Raytracing.");
    register_node_type<GLTFSceneNode>("GLTF Scene", "Loads a glTF/GLB scene file.");
    register_node_type<FBXSceneNode>("FBX Scene", "Loads an FBX scene file.");
    register_node_type<PBRTSceneNode>("PBRT Scene", "Loads a pbrt-v4 scene file.");
    register_node_type<WindowNode>("Window", "Outputs to a window.");
    register_node_type<HDRImageSource>("HDR Image Source", "Loads an HDR image.");
    register_node_type<LDRImageSource>("LDR Image Source", "Loads a LDR image.");
    register_node_type<ImageSink>("Image Sink", "Stores a graph output as image file.");
    register_node_type<HostImageSink>("Host Image Sink", "Copies images to host memory.");
    register_node_type<HostBufferSink>("Host Buffer Sink",
                                       "Copies bytes of a buffer to host memory.");
    register_node_type<HostImageSource>("Host Image Source",
                                        "Outputs an image uploaded by the host.");
    register_node_type<HostBufferSource>("Host Buffer Source",
                                         "Outputs bytes uploaded by the host.");
    register_node_type<ImGuiNode>("ImGui",
                                  "Renders ImGui draw callbacks onto a window's canvas, in place.");
    register_node_type<MeanToBuffer>(
        "Mean", "Computes the mean of an image and outputs it as a single buffer element.");
    register_node_type<MedianApproxNode>("Median (Approximation)",
                                         "Computes an approximation of the median of a component.");
    register_node_type<PathDebugNode>(
        "Path Debugger",
        "Inspects the paths a renderer records: path overlay and inspector, directional sampling "
        "maps against BSDF and recorded-pdf references, a scene heatmap and filtered re-renders.");
    register_node_type<Reduce>("Reduce", "Reduce values of multiple input images.");
    register_node_type<MCPGDistanceGuidingNode>(
        "Guiding (MCPG Distance)",
        "Markov-chain distance guiding for a path tracer's volume pass.");
    register_node_type<MCPGGuidingNode>(
        "Guiding (MCPG)", "Markov-chain path guiding for a path tracer's guiding slot.");
    register_node_type<SSMMGuidingNode>(
        "Guiding (SSMM)",
        "Screen-space mixture models by Dittebrandt et al. (2023) for a path tracer's "
        "guiding slot.");
    register_node_type<RenderPT>("Render (Path-traced)",
                                 "Path-traced renderer using BSDF-sampling path tracer.");
    register_node_type<RenderRestirDI>(
        "Render (ReSTIR DI)",
        "Screen-space ReSTIR direct illumination with spatiotemporal reservoir reuse.");
    register_node_type<RenderRestirPT>(
        "Render (ReSTIR PT)",
        "ReSTIR path tracing with the hybrid shift, reciprocal neighbor pairs or "
        "compatibility-guided neighbor selection.");
    register_node_type<Shadertoy>("Shadertoy",
                                  "Execute Shadertoy-like shaders (Limited implementation).");
    register_node_type<SVGF>("Denoiser (SVGF)", "Spatiotemporal Variance-Guided Filtering.");
    register_node_type<SVGFVarianceEstimate>(
        "SVGF Variance Estimate", "Estimates the variance of accumulated irradiance for SVGF.",
        false);
    register_node_type<SVGFFilter>("SVGF Filter", "One edge-avoiding filter level of SVGF.", false);
    register_node_type<SVGFTAA>(
        "SVGF TAA",
        "Temporal anti-aliasing with the gbuffer's motion vectors, re-modulates the albedo.");
    register_node_type<SwapchainBlit>("Swapchain Blit",
                                      "Blits a graph image onto a Window node's canvas, in place.");
    register_node_type<TAA>("TAA", "Temporal Anti-Aliasing.");
    register_node_type<Tonemap>("Tonemap", "Convert a HDR image to LDR using various tonemaps.");
    register_node_type<VideoSource>("Video Source",
                                    "Decodes a video file with the Vulkan hardware decoder.");
    register_node_type<VideoSink>("Video Sink",
                                  "Encodes a graph output with the Vulkan hardware encoder.");
    register_node_type<VKDTFilmcurv>("Curves", "Adjust brightness and contrast. Ported from VKDT.");

    register_node<Reduce>(
        "Add", "Add values of multiple input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "accumulator + current_value"}}));
    register_node<Reduce>(
        "Multiply", "Multiply values of multiple input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "accumulator * current_value"}}));
    register_node<Reduce>(
        "Divide", "Divide values of multiple input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "accumulator / current_value"}}));
    register_node<Reduce>(
        "Subtract", "Subtract values of multiple input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "accumulator - current_value"}}));
    register_node<Reduce>(
        "Min", "Compute minimum over all input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "min(accumulator, current_value)"}}));
    register_node<Reduce>(
        "Max", "Compute maximum over all input images.",
        nlohmann::json({{"initial value", ""}, {"reduction", "max(accumulator, current_value)"}}));

    register_node<Reduce>(
        "Alpha Blend (Premultiplied, Front-to-Back)",
        "Porter-Duff over compositing of multiple images, input 0 on top. Inputs must be "
        "premultiplied.",
        nlohmann::json({{"initial value", "vec4(0)"},
                        {"reduction", "accumulator + current_value * (1.0 - accumulator.a)"}}));
    register_node<Reduce>(
        "Alpha Blend (Premultiplied, Back-to-Front)",
        "Porter-Duff over compositing of multiple images, last input on top. Inputs must be "
        "premultiplied.",
        nlohmann::json({{"initial value", "vec4(0)"},
                        {"reduction", "current_value + accumulator * (1.0 - current_value.a)"}}));
    register_node<Reduce>(
        "Alpha Blend (Front-to-Back)",
        "Porter-Duff over compositing of multiple images with straight alpha, input 0 on top.",
        nlohmann::json(
            {{"initial value", "vec4(0)"},
             {"reduction",
              "vec4((accumulator.rgb * accumulator.a + current_value.rgb * current_value.a * "
              "(1.0 - accumulator.a)) / max(accumulator.a + current_value.a * (1.0 - "
              "accumulator.a), 1e-8), accumulator.a + current_value.a * (1.0 - accumulator.a))"}}));
    register_node<Reduce>(
        "Alpha Blend (Back-to-Front)",
        "Porter-Duff over compositing of multiple images with straight alpha, last input on top.",
        nlohmann::json(
            {{"initial value", "vec4(0)"},
             {"reduction",
              "vec4((current_value.rgb * current_value.a + accumulator.rgb * accumulator.a * "
              "(1.0 - current_value.a)) / max(current_value.a + accumulator.a * (1.0 - "
              "current_value.a), 1e-8), current_value.a + accumulator.a * (1.0 - "
              "current_value.a))"}}));
}

void NodeRegistry::load_config(const NodeHandle& node, const nlohmann::json& config) {
    std::vector<std::string> problems;
    // not in a graph yet
    std::ignore = node->load_config(config, problems);
    if (!problems.empty()) {
        throw std::invalid_argument{fmt::format("{}", fmt::join(problems, "; "))};
    }
}

} // namespace merian
