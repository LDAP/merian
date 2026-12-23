#include "merian-graph/nodes/oidn/oidn.hpp"

#include "merian-graph/nodes/oidn/oidn_weights.hpp"
#include "merian/io/file_loader.hpp"

#include <array>
#include <filesystem>

namespace merian {

namespace {

// per quality, for noise-free features
constexpr std::array<const char*, 2> WEIGHTS = {
    "rt_hdr_calb_cnrm_small",
    "rt_hdr_calb_cnrm",
};

std::filesystem::path find_weights(const FileLoader& file_loader, const std::string& name) {
    const std::string file_name = name + ".tza";
#ifdef MERIAN_OIDN_WEIGHTS_DIR
    if (const std::filesystem::path path =
            std::filesystem::path(MERIAN_OIDN_WEIGHTS_DIR) / file_name;
        std::filesystem::exists(path)) {
        return path;
    }
#endif
    if (const auto path = file_loader.find_file(std::filesystem::path("oidn") / file_name)) {
        return *path;
    }
    throw std::runtime_error{
        fmt::format("{} not found: configure merian with -Doidn=enabled", file_name)};
}

} // namespace

OIDN::OIDN() {
    set_denox_onnx();
}

DeviceSupportInfo OIDN::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DenoxNetwork::query_device_support(query_info);
}

void OIDN::set_denox_onnx() {
    const std::string name = WEIGHTS[static_cast<uint32_t>(quality)];
    denox->set_onnx(name, [name](const ContextHandle& context) {
        return oidn_weights_to_onnx(
            FileLoader::load_file_as_string(find_weights(*context->get_file_loader(), name)));
    });
}

Subgraph OIDN::describe_subgraph() {
    Subgraph subgraph;
    subgraph.add_node("exposure", exposure);
    subgraph.add_connection(".src", "exposure.src");

    subgraph.add_node("encode", encode);
    subgraph.add_connection(".src", "encode.src");
    subgraph.add_connection(".gbuffer", "encode.gbuffer");
    subgraph.add_connection("exposure.luminance", "encode.luminance");

    subgraph.add_node("denox", denox);
    subgraph.add_connection("encode.tensor", fmt::format("denox.{}", OIDN_INPUT));

    subgraph.add_node("decode", decode);
    subgraph.add_connection(fmt::format("denox.{}", OIDN_OUTPUT), "decode.tensor");
    subgraph.add_connection("exposure.luminance", "decode.luminance");
    subgraph.add_connection("decode.out", ".out");
    subgraph.add_pass_through(".src", ".out");
    return subgraph;
}

OIDN::NodeStatusFlags OIDN::properties(Properties& config) {
    NodeStatusFlags flags = encode->properties(config);
    int selected = static_cast<int>(quality);
    if (config.config_options("quality", selected, {"fast", "balanced"},
                              Properties::OptionsStyle::COMBO)) {
        quality = static_cast<Quality>(selected);
        set_denox_onnx();
        flags |= NEEDS_RECONNECT;
    }
    if (config_denox_tuning(config, tuning)) {
        denox->set_tuning(tuning);
        flags |= NEEDS_RECONNECT;
    }
    return flags;
}

} // namespace merian
