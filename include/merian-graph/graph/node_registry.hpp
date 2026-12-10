#pragma once

#include "merian-graph/graph/node.hpp"
#include "merian/plugin/plugins.hpp"

#include <string>

namespace merian {

template <typename NodeClass> NodeHandle create_node() {
    return std::make_shared<NodeClass>();
}

class NodeRegistry {

    using NodeType = std::type_index;

  public:
    using NodeFactory = std::function<NodeHandle()>;

    struct NodeTypeInfo {
        const std::string node_type_name;
        const std::string description;
        const NodeFactory factory;
    };

    struct NodeInfo {
        const NodeType type;
        const std::string name;
        const std::string description;
        const std::optional<nlohmann::json> config = std::nullopt;
    };

  public:
    static NodeRegistry& get_instance();

    NodeRegistry& operator=(const NodeRegistry&) = delete;
    NodeRegistry(const NodeRegistry&) = delete;

    // Discovers merian plugins and lets them register node types via their merian_register_nodes
    // hook. Runs the discovery once; later calls are no-ops.
    void load_from_plugins();

    // Adds a new node type to this registy.
    //
    // If add_default_config is true a node with empty config is added.
    template <typename NODE_TYPE>
    void register_node_type(const std::string& node_type_name,
                            const std::string& description,
                            const bool add_default_config = true) {
        register_node_type<NODE_TYPE>(
            NodeTypeInfo{node_type_name, description, create_node<NODE_TYPE>}, add_default_config);
    }

    // Adds a new node type to this registy.
    //
    // If add_default_config is true a node with empty config is added.
    template <typename NODE_TYPE>
    void register_node_type(const NodeTypeInfo& node_info, const bool add_default_config = true) {
        const NodeType type = typeid(std::remove_pointer_t<NODE_TYPE>);
        if (type_name_to_type.contains(node_info.node_type_name)) {
            throw std::invalid_argument{
                fmt::format("node with name {} already exists.", node_info.node_type_name)};
        }
        if (type_to_type_info.contains(type)) {
            throw std::invalid_argument{
                fmt::format("node with type {} already exists.", type.name())};
        }

        type_name_to_type.try_emplace(node_info.node_type_name, type);
        auto [it, _] = type_to_type_info.try_emplace(type, node_info);

        if (add_default_config) {
            try {
                register_node<NODE_TYPE>(it->second.node_type_name, it->second.description);
            } catch (const std::invalid_argument& e) {
                // revert...
                type_name_to_type.erase(it->second.node_type_name);
                type_to_type_info.erase(type);

                throw e;
            }
        }
    }

    // Adds a new node type to this registy.
    //
    // If add_default_config is true a node with empty config is added.
    template <typename NODE_TYPE>
    void register_node_type(NodeTypeInfo&& node_info, const bool add_default_config = true)
        requires(std::is_base_of_v<Node, NODE_TYPE>)
    {
        const NodeType type = typeid(std::remove_pointer_t<NODE_TYPE>);
        if (type_name_to_type.contains(node_info.node_type_name)) {
            throw std::invalid_argument{
                fmt::format("node with type name {} already exists.", node_info.node_type_name)};
        }
        if (type_to_type_info.contains(type)) {
            throw std::invalid_argument{
                fmt::format("node with type {} already exists.", type.name())};
        }

        type_name_to_type.try_emplace(node_info.node_type_name, type);
        auto [it, _] = type_to_type_info.try_emplace(type, std::move(node_info));

        if (add_default_config) {
            try {
                register_node<NODE_TYPE>(it->second.node_type_name, it->second.description);
            } catch (const std::invalid_argument& e) {
                // revert...
                type_name_to_type.erase(it->second.node_type_name);
                type_to_type_info.erase(type);

                throw e;
            }
        }
    }

    template <typename NODE_TYPE>
    void register_node(const std::string& name,
                       const std::string& description,
                       const std::optional<nlohmann::json>& config = std::nullopt) {
        const std::string& type_name = node_type_name<NODE_TYPE>();
        register_node(type_name, name, description, config);
    }

    void register_node(const std::string& type_name,
                       const std::string& name,
                       const std::string& description,
                       const std::optional<nlohmann::json>& config = std::nullopt) {
        assert_node_type_exists(type_name);
        if (node_name_to_node_info.contains(name)) {
            throw std::invalid_argument{fmt::format("node with name {} already exists.", name)};
        }

        node_name_to_node_info.try_emplace(name, type_name_to_type.at(type_name), name, description,
                                           config);
        nodes.emplace_back(name);
        std::sort(nodes.begin(), nodes.end());
    }

    const std::vector<std::string>& node_names() const {
        return nodes;
    }

    auto node_type_names() const {
        return std::views::keys(type_name_to_type);
    }

    auto node_types() const {
        return std::views::keys(type_to_type_info);
    }

    NodeHandle create_node_from_name(const std::string& name) {
        assert_node_name_exists(name);
        NodeInfo& node_info = node_name_to_node_info.at(name);
        NodeHandle node = type_to_type_info.at(node_info.type).factory();

        if (node_info.config) {
            load_config(node, *node_info.config);
        }

        return node;
    }

    NodeHandle create_node_from_type(const NodeType& type,
                                     const std::optional<nlohmann::json>& config = std::nullopt) {
        assert_node_type_exists(type);
        NodeHandle node = type_to_type_info.at(type).factory();

        if (config) {
            load_config(node, *config);
        }

        return node;
    }

    NodeHandle create_node_from_type(const std::string& type_name,
                                     const std::optional<nlohmann::json>& config = std::nullopt) {
        assert_node_type_exists(type_name);
        const NodeType& type = type_name_to_type.at(type_name);
        return create_node_from_type(type, config);
    }

    NodeType node_type(const NodeHandle& node) const {
        assert_node_type_exists(node);
        return typeindex_from_pointer(node);
    }

    // shortcut for node_info(node).node_type_name;
    const std::string& node_type_name(const NodeHandle& node) const {
        return node_type_info(node).node_type_name;
    }

    const std::string& node_type_name(const NodeType& type) const {
        return node_type_info(type).node_type_name;
    }

    const NodeTypeInfo& node_type_info(const NodeHandle& node) const {
        assert_node_type_exists(node);
        return type_to_type_info.at(typeindex_from_pointer(node));
    }

    const NodeTypeInfo& node_type_info(const std::string& node_type_name) const {
        assert_node_type_exists(node_type_name);
        return type_to_type_info.at(type_name_to_type.at(node_type_name));
    }

    const NodeInfo& node_info(const std::string& node_name) const {
        assert_node_name_exists(node_name);
        return node_name_to_node_info.at(node_name);
    }

    const NodeTypeInfo& node_type_info(const NodeType& type) const {
        if (!type_to_type_info.contains(type)) {
            throw std::invalid_argument{
                fmt::format("node with type {} was not registered.", type.name())};
        }
        return type_to_type_info.at(type);
    }

    template <typename NODE_TYPE> const NodeTypeInfo& node_type_info() const {
        const NodeType type = typeid(std::remove_pointer_t<NODE_TYPE>);
        return node_type_info(type);
    }

    // shortcut for node_info<TYPE>().node_type_name;
    template <typename NODE_TYPE> const std::string& node_type_name() const {
        return node_type_info<NODE_TYPE>().node_type_name;
    }

  private:
    NodeRegistry();

    // Throws invalid_argument naming the problems.
    static void load_config(const NodeHandle& node, const nlohmann::json& config);

    void assert_node_name_exists(const std::string& node_name) const {
        if (!node_name_to_node_info.contains(node_name)) {
            throw std::invalid_argument{
                fmt::format("node with name {} was not registered.", node_name)};
        }
    }
    void assert_node_type_exists(const std::string& type_name) const {
        if (!type_name_to_type.contains(type_name)) {
            throw std::invalid_argument{
                fmt::format("node with type name {} was not registered.", type_name)};
        }
    }
    void assert_node_type_exists(const NodeHandle& node) const {
        if (!type_to_type_info.contains(typeindex_from_pointer(node))) {
            throw std::invalid_argument{fmt::format("node with type {} was not registered.",
                                                    typeindex_from_pointer(node).name())};
        }
    }
    void assert_node_type_exists(const NodeType& type) const {
        if (!type_to_type_info.contains(type)) {
            throw std::invalid_argument{
                fmt::format("node with type {} was not registered.", type.name())};
        }
    }

  private:
    // Released last: the factories below hold plugin code.
    std::vector<PluginHandle> plugins;

    std::vector<std::string> nodes;
    std::map<std::string, NodeInfo> node_name_to_node_info;

    std::map<std::string, NodeType> type_name_to_type;
    std::map<NodeType, NodeTypeInfo> type_to_type_info;
};

} // namespace merian
