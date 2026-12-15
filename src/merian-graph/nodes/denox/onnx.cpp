#include "merian-graph/nodes/denox/onnx.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <stdexcept>

// Field numbers: https://github.com/onnx/onnx/blob/main/onnx/onnx.proto, wire format:
// https://protobuf.dev/programming-guides/encoding
namespace merian {

namespace {

constexpr uint32_t WIRE_VARINT = 0;
constexpr uint32_t WIRE_FIXED64 = 1;
constexpr uint32_t WIRE_BYTES = 2;
constexpr uint32_t WIRE_FIXED32 = 5;

constexpr int64_t IR_VERSION = 10;
constexpr int64_t OPSET_VERSION = 18;

constexpr uint32_t MODEL_IR_VERSION = 1;
constexpr uint32_t MODEL_PRODUCER = 2;
constexpr uint32_t MODEL_GRAPH = 7;
constexpr uint32_t MODEL_OPSET = 8;
constexpr uint32_t GRAPH_NODE = 1;
constexpr uint32_t GRAPH_NAME = 2;
constexpr uint32_t GRAPH_INITIALIZER = 5;
constexpr uint32_t GRAPH_INPUT = 11;
constexpr uint32_t GRAPH_OUTPUT = 12;
constexpr uint32_t VALUE_NAME = 1;
constexpr uint32_t TENSOR_NAME = 8;

void append_varint(std::string& out, uint64_t value) {
    while (value >= 0x80) {
        out.push_back(static_cast<char>((value & 0x7F) | 0x80));
        value >>= 7;
    }
    out.push_back(static_cast<char>(value));
}

void append_integer(std::string& out, const uint32_t field, const int64_t value) {
    append_varint(out, (field << 3) | WIRE_VARINT);
    append_varint(out, static_cast<uint64_t>(value));
}

void append_bytes(std::string& out, const uint32_t field, const std::string_view bytes) {
    append_varint(out, (field << 3) | WIRE_BYTES);
    append_varint(out, bytes.size());
    out.append(bytes);
}

uint64_t read_varint(std::string_view& in) {
    uint64_t value = 0;
    for (uint32_t shift = 0; shift < 64 && !in.empty(); shift += 7) {
        const auto byte = static_cast<uint8_t>(in.front());
        in.remove_prefix(1);
        value |= static_cast<uint64_t>(byte & 0x7F) << shift;
        if ((byte & 0x80) == 0) {
            return value;
        }
    }
    throw std::runtime_error{"not an ONNX model"};
}

std::string_view read_bytes(std::string_view& in, const uint64_t size) {
    if (size > in.size()) {
        throw std::runtime_error{"not an ONNX model"};
    }
    const std::string_view bytes = in.substr(0, size);
    in.remove_prefix(size);
    return bytes;
}

// The contents of every message, string or bytes field with this number.
std::vector<std::string_view> read_fields(std::string_view message, const uint32_t field) {
    std::vector<std::string_view> fields;
    while (!message.empty()) {
        const uint64_t key = read_varint(message);
        std::string_view bytes;
        switch (key & 7) {
        case WIRE_VARINT:
            read_varint(message);
            break;
        case WIRE_FIXED64:
            read_bytes(message, 8);
            break;
        case WIRE_BYTES:
            bytes = read_bytes(message, read_varint(message));
            if (key >> 3 == field) {
                fields.push_back(bytes);
            }
            break;
        case WIRE_FIXED32:
            read_bytes(message, 4);
            break;
        default:
            throw std::runtime_error{"not an ONNX model"};
        }
    }
    return fields;
}

std::vector<std::string>
read_names(const std::string_view graph, const uint32_t field, const uint32_t name_field) {
    std::vector<std::string> names;
    for (const std::string_view entry : read_fields(graph, field)) {
        for (const std::string_view name : read_fields(entry, name_field)) {
            names.emplace_back(name);
        }
    }
    return names;
}

std::string image_info(const std::string& name, const int64_t channels) {
    std::string shape;
    const auto add_dimension = [&](const std::string& dimension) {
        append_bytes(shape, 1, dimension);
    };
    std::string dimension;
    append_integer(dimension, 1, 1);
    add_dimension(dimension);
    dimension.clear();
    append_integer(dimension, 1, channels);
    add_dimension(dimension);
    for (const char* const axis : {"height", "width"}) {
        dimension.clear();
        append_bytes(dimension, 2, fmt::format("{}_{}", name, axis));
        add_dimension(dimension);
    }

    std::string tensor_type;
    append_integer(tensor_type, 1, static_cast<int64_t>(ONNXWriter::DataType::Float16));
    append_bytes(tensor_type, 2, shape);
    std::string type;
    append_bytes(type, 1, tensor_type);
    std::string info;
    append_bytes(info, VALUE_NAME, name);
    append_bytes(info, 2, type);
    return info;
}

std::string_view as_bytes(const std::vector<int64_t>& values) {
    return {reinterpret_cast<const char*>(values.data()), values.size() * sizeof(int64_t)};
}

} // namespace

ONNXInterface onnx_read_interface(const std::string_view onnx) {
    const std::vector<std::string_view> graphs = read_fields(onnx, MODEL_GRAPH);
    if (graphs.size() != 1) {
        throw std::runtime_error{"not an ONNX model"};
    }
    ONNXInterface tensors{
        .inputs = read_names(graphs.front(), GRAPH_INPUT, VALUE_NAME),
        .outputs = read_names(graphs.front(), GRAPH_OUTPUT, VALUE_NAME),
    };
    // older models list their weights as inputs too
    const std::vector<std::string> initializers =
        read_names(graphs.front(), GRAPH_INITIALIZER, TENSOR_NAME);
    std::erase_if(tensors.inputs, [&](const std::string& input) {
        return std::ranges::find(initializers, input) != initializers.end();
    });
    return tensors;
}

ONNXWriter::Attribute ONNXWriter::Attribute::integer(std::string name, const int64_t value) {
    return {.name = std::move(name), .integers = {value}};
}

ONNXWriter::Attribute ONNXWriter::Attribute::list(std::string name, std::vector<int64_t> values) {
    return {.name = std::move(name), .integers = std::move(values), .is_list = true};
}

ONNXWriter::Attribute ONNXWriter::Attribute::text(std::string name, std::string value) {
    return {.name = std::move(name), .string = std::move(value)};
}

void ONNXWriter::add_input(const std::string& name, const int64_t channels) {
    append_bytes(inputs, GRAPH_INPUT, image_info(name, channels));
}

void ONNXWriter::add_output(const std::string& name, const int64_t channels) {
    append_bytes(outputs, GRAPH_OUTPUT, image_info(name, channels));
}

void ONNXWriter::add_initializer(const std::string& name,
                                 const DataType type,
                                 const std::vector<int64_t>& shape,
                                 const std::string_view data) {
    std::string tensor;
    for (const int64_t dimension : shape) {
        append_integer(tensor, 1, dimension);
    }
    append_integer(tensor, 2, static_cast<int64_t>(type));
    append_bytes(tensor, TENSOR_NAME, name);
    append_bytes(tensor, 9, data);
    append_bytes(initializers, GRAPH_INITIALIZER, tensor);
}

void ONNXWriter::add_initializer(const std::string& name, const std::vector<int64_t>& values) {
    add_initializer(name, DataType::Int64, {static_cast<int64_t>(values.size())}, as_bytes(values));
}

void ONNXWriter::add_initializer(const std::string& name, const int64_t value) {
    add_initializer(name, DataType::Int64, {}, as_bytes({value}));
}

void ONNXWriter::add_node(const std::string& op,
                          const std::vector<std::string>& inputs,
                          const std::string& output,
                          const std::vector<Attribute>& attributes) {
    constexpr int64_t ATTRIBUTE_INT = 2;
    constexpr int64_t ATTRIBUTE_STRING = 3;
    constexpr int64_t ATTRIBUTE_INTS = 7;

    std::string node;
    for (const std::string& input : inputs) {
        append_bytes(node, 1, input);
    }
    append_bytes(node, 2, output);
    append_bytes(node, 3, output);
    append_bytes(node, 4, op);
    for (const Attribute& attribute : attributes) {
        std::string serialized;
        append_bytes(serialized, 1, attribute.name);
        int64_t type = ATTRIBUTE_STRING;
        if (attribute.is_list) {
            type = ATTRIBUTE_INTS;
            for (const int64_t value : attribute.integers) {
                append_integer(serialized, 8, value);
            }
        } else if (!attribute.integers.empty()) {
            type = ATTRIBUTE_INT;
            append_integer(serialized, 3, attribute.integers.front());
        } else {
            append_bytes(serialized, 4, attribute.string);
        }
        append_integer(serialized, 20, type);
        append_bytes(node, 5, serialized);
    }
    append_bytes(nodes, GRAPH_NODE, node);
}

std::string ONNXWriter::finish() const {
    std::string graph = nodes;
    append_bytes(graph, GRAPH_NAME, "graph");
    graph += initializers + inputs + outputs;

    std::string opset;
    append_bytes(opset, 1, "");
    append_integer(opset, 2, OPSET_VERSION);

    std::string model;
    append_integer(model, MODEL_IR_VERSION, IR_VERSION);
    append_bytes(model, MODEL_PRODUCER, "merian");
    append_bytes(model, MODEL_GRAPH, graph);
    append_bytes(model, MODEL_OPSET, opset);
    return model;
}

} // namespace merian
