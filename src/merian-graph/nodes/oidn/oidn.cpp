#include "merian-graph/nodes/oidn/oidn.hpp"

#include "merian-graph/graph/errors.hpp"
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

DeviceSupportInfo OIDN::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DenoxNetwork::query_device_support(query_info);
}

void OIDN::initialize(const ContextHandle& context,
                      [[maybe_unused]] const ResourceAllocatorHandle& allocator) {
    this->context = context;
}

DenoxNetworkHandle OIDN::create_network() const {
    const std::string name = WEIGHTS[static_cast<uint32_t>(quality)];
    const std::string weights =
        FileLoader::load_file_as_string(find_weights(*context->get_file_loader(), name));
    return DenoxNetwork::create(
        denox_compile(context, oidn_weights_to_onnx(weights), name, tuning));
}

Subgraph OIDN::describe_subgraph() {
    if (!load_error.empty()) {
        throw graph_errors::node_error{load_error};
    }
    if (!network) {
        try {
            network = create_network();
        } catch (const std::runtime_error& e) {
            load_error = e.what();
            throw graph_errors::node_error{load_error};
        }
        encode->set_network(network);
        decode->set_network(network);
    }

    Subgraph subgraph;
    subgraph.add_node("exposure", exposure);
    subgraph.add_connection(".src", "exposure.src");

    subgraph.add_node("encode", encode);
    subgraph.add_connection(".src", "encode.src");
    subgraph.add_connection(".gbuffer", "encode.gbuffer");
    subgraph.add_connection("exposure.luminance", "encode.luminance");

    const std::vector<std::string> outputs = network->add_to(subgraph, {"encode.tensor"});

    subgraph.add_node("decode", decode);
    subgraph.add_connection(outputs.front(), "decode.tensor");
    subgraph.add_connection("exposure.luminance", "decode.luminance");
    subgraph.add_connection("decode.out", ".out");
    subgraph.add_pass_through(".src", ".out");
    return subgraph;
}

OIDN::NodeStatusFlags OIDN::properties(Properties& config) {
    int selected = static_cast<int>(quality);
    bool needs_reload = config.config_options("quality", selected, {"fast", "balanced"},
                                              Properties::OptionsStyle::COMBO);
    quality = static_cast<Quality>(selected);
    needs_reload |= config_denox_tuning(config, tuning);
    if (needs_reload) {
        network.reset();
        load_error.clear();
        return NEEDS_RECONNECT;
    }
    return {};
}

} // namespace merian
