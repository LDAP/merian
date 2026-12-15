#include "merian-graph/nodes/denox/denox.hpp"

#include "merian-graph/graph/errors.hpp"
#include "merian/io/file_loader.hpp"

#include <filesystem>

namespace merian {

DeviceSupportInfo DenoxNode::query_device_support(const DeviceSupportQueryInfo& query_info) {
    return DenoxNetwork::query_device_support(query_info);
}

void DenoxNode::initialize(const ContextHandle& context,
                           [[maybe_unused]] const ResourceAllocatorHandle& allocator) {
    this->context = context;
}

Subgraph DenoxNode::describe_subgraph() {
    if (config_path.empty()) {
        throw graph_errors::node_error{"no file set"};
    }
    if (!load_error.empty()) {
        throw graph_errors::node_error{load_error};
    }
    if (!network) {
        const std::filesystem::path path =
            context->get_file_loader()->find_file(config_path).value_or(config_path);
        if (!std::filesystem::exists(path)) {
            throw graph_errors::node_error{fmt::format("file does not exist: {}", path.string())};
        }
        try {
            network = DenoxNetwork::create(
                path.extension() == ".dnx"
                    ? DNXModel::create(FileLoader::load_file_as_blob(path))
                    : denox_compile(context, FileLoader::load_file_as_string(path),
                                    path.stem().string(), tuning));
        } catch (const std::runtime_error& e) {
            load_error = e.what();
            throw graph_errors::node_error{load_error};
        }
        input_images->set_network(network);
        output_images->set_network(network);
    }

    Subgraph subgraph;
    subgraph.add_node("input", input_images);
    std::vector<std::string> inputs;
    for (uint32_t i = 0; i < network->get_model().get_inputs().size(); i++) {
        subgraph.add_connection(fmt::format(".{}", network->get_input(i).name),
                                fmt::format("input.image_{}", i));
        inputs.push_back(fmt::format("input.tensor_{}", i));
    }
    const std::vector<std::string> outputs = network->add_to(subgraph, inputs);
    subgraph.add_node("output", output_images);
    for (uint32_t i = 0; i < outputs.size(); i++) {
        subgraph.add_connection(outputs[i], fmt::format("output.tensor_{}", i));
        subgraph.add_connection(fmt::format("output.image_{}", i),
                                fmt::format(".{}", network->get_output(i).name));
    }
    return subgraph;
}

DenoxNode::NodeStatusFlags DenoxNode::properties(Properties& config) {
    bool needs_reload = config.config_path("path", config_path, "an ONNX or a DNX file");
    needs_reload |= config_denox_tuning(config, tuning);
    if (network) {
        config.output_text("{} dispatches", network->get_model().get_dispatches().size());
    }
    if (needs_reload) {
        network.reset();
        load_error.clear();
        return NEEDS_RECONNECT;
    }
    return {};
}

} // namespace merian
