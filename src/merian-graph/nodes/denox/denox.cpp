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

void DenoxNode::set_onnx(const std::string& name, const LoadONNX& load) {
    onnx_name = name;
    load_onnx = load;
    network.reset();
    load_error.clear();
}

void DenoxNode::set_tuning(const DenoxTuning tuning) {
    this->tuning = tuning;
    network.reset();
    load_error.clear();
}

DenoxNetworkHandle DenoxNode::load_network() const {
    if (load_onnx) {
        return DenoxNetwork::create(denox_compile(context, load_onnx(context), onnx_name, tuning));
    }
    if (config_path.empty()) {
        throw graph_errors::node_error{"no file set"};
    }
    const std::filesystem::path path =
        context->get_file_loader()->find_file(config_path).value_or(config_path);
    if (!std::filesystem::exists(path)) {
        throw graph_errors::node_error{fmt::format("file does not exist: {}", path.string())};
    }
    return DenoxNetwork::create(path.extension() == ".dnx"
                                    ? DNXModel::create(FileLoader::load_file_as_blob(path))
                                    : denox_compile(context, FileLoader::load_file_as_string(path),
                                                    path.stem().string(), tuning));
}

Subgraph DenoxNode::describe_subgraph() {
    if (!load_error.empty()) {
        throw graph_errors::node_error{load_error};
    }
    if (!network) {
        try {
            network = load_network();
        } catch (const graph_errors::node_error&) {
            throw;
        } catch (const std::runtime_error& e) {
            load_error = e.what();
            throw graph_errors::node_error{load_error};
        }
    }

    Subgraph subgraph;
    std::vector<std::string> inputs;
    for (uint32_t i = 0; i < network->get_model().get_inputs().size(); i++) {
        inputs.push_back(fmt::format(".{}", network->get_input(i).name));
    }
    const std::vector<std::string> outputs = network->add_to(subgraph, inputs);
    for (uint32_t i = 0; i < outputs.size(); i++) {
        subgraph.add_connection(outputs[i], fmt::format(".{}", network->get_output(i).name));
    }
    return subgraph;
}

DenoxNode::NodeStatusFlags DenoxNode::properties(Properties& config) {
    bool needs_reload = false;
    if (!load_onnx) {
        needs_reload |= config.config_path("path", config_path, "an ONNX or a DNX file");
    }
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
