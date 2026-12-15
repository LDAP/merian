#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace merian {

// The names of the tensors an ONNX model receives and returns.
struct ONNXInterface {
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
};

// Throws std::runtime_error if it is no ONNX model.
ONNXInterface onnx_read_interface(const std::string_view onnx);

// Builds an ONNX model with half precision images of dynamic width and height.
class ONNXWriter {
  public:
    enum class DataType : int32_t {
        Float32 = 1,
        Int64 = 7,
        Float16 = 10,
    };

    struct Attribute {
        std::string name;
        std::vector<int64_t> integers{};
        std::string string{};
        bool is_list = false;

        static Attribute integer(std::string name, const int64_t value);
        static Attribute list(std::string name, std::vector<int64_t> values);
        static Attribute text(std::string name, std::string value);
    };

    // Layout 1 x channels x height x width.
    void add_input(const std::string& name, const int64_t channels);

    void add_output(const std::string& name, const int64_t channels);

    void add_initializer(const std::string& name,
                         const DataType type,
                         const std::vector<int64_t>& shape,
                         const std::string_view data);

    void add_initializer(const std::string& name, const std::vector<int64_t>& values);

    // A scalar.
    void add_initializer(const std::string& name, const int64_t value);

    void add_node(const std::string& op,
                  const std::vector<std::string>& inputs,
                  const std::string& output,
                  const std::vector<Attribute>& attributes = {});

    // The serialized model.
    std::string finish() const;

  private:
    // GraphProto fields, serialized
    std::string nodes;
    std::string initializers;
    std::string inputs;
    std::string outputs;
};

} // namespace merian
