#pragma once

#include "merian-graph/connectors/buffer/tensor_info.hpp"
#include "merian/utils/blob.hpp"

#include <vulkan/vulkan.hpp>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace merian {

class DNXModel;
using DNXModelHandle = std::shared_ptr<const DNXModel>;

// A neural network compiled by denox (Sassie et al., https://github.com/kistenklaus/denox): compute
// dispatches in order, the tensors they access and the sizes of both as functions of the input
// extents.
class DNXModel {
  public:
    static constexpr uint32_t NONE = ~0u;

    // A constant, or the index of a value evaluate() returns.
    struct Size {
        bool symbolic = false;
        int64_t value = 0;

        int64_t operator()(const std::vector<int64_t>& values) const {
            return symbolic ? values[static_cast<std::size_t>(value)] : value;
        }
    };

    // Several tensors may share a buffer.
    struct Tensor {
        std::string name;
        uint32_t buffer = 0;
        Size offset;
        Size size;

        TensorFormat format = TensorFormat::HWC;
        TensorType type = TensorType::F16;
        Size width;
        Size height;
        Size channels;

        // its constant contents, empty for a tensor written by the host or a dispatch
        const uint8_t* data = nullptr;
        std::size_t data_size = 0;
    };

    struct Binding {
        uint32_t binding;
        uint32_t tensor;
        bool reads;
        bool writes;
    };

    struct PushConstant {
        uint32_t offset;
        // in bytes
        uint32_t size;
        Size value;
    };

    struct Dispatch {
        std::string name;
        std::string entry_point;
        const uint32_t* spirv;
        std::size_t spirv_size;
        // 0 leaves it to the driver
        uint32_t subgroup_size = 0;
        std::array<Size, 3> group_count;
        uint32_t push_constant_size = 0;
        std::vector<PushConstant> push_constants;
        std::vector<Binding> bindings;
    };

    // Throws std::runtime_error if it is no valid DNX model or uses unsupported features.
    static DNXModelHandle create(const BlobHandle& dnx);

    const std::vector<Size>& get_buffer_sizes() const {
        return buffer_sizes;
    }

    const std::vector<Tensor>& get_tensors() const {
        return tensors;
    }

    const std::vector<Dispatch>& get_dispatches() const {
        return dispatches;
    }

    bool needs_cooperative_matrix() const {
        return cooperative_matrix;
    }

    // Indices into get_tensors().
    const std::vector<uint32_t>& get_inputs() const {
        return inputs;
    }

    const std::vector<uint32_t>& get_outputs() const {
        return outputs;
    }

    // The symbolic values for the extent of each input, in order. Throws std::runtime_error if the
    // network does not accept them.
    std::vector<int64_t> evaluate(const std::vector<vk::Extent2D>& input_extents) const;

  private:
    enum class Op : uint8_t {
        Add,
        Sub,
        Mul,
        Div,
        Mod,
        Min,
        Max,
    };

    struct Operation {
        Op op;
        Size lhs;
        Size rhs;
    };

    // holds the SPIR-V and the tensor contents
    BlobHandle dnx;

    std::vector<Size> buffer_sizes;
    std::vector<Tensor> tensors;
    std::vector<Dispatch> dispatches;
    std::vector<uint32_t> inputs;
    std::vector<uint32_t> outputs;

    bool cooperative_matrix = false;

    uint32_t variable_count = 0;
    std::vector<Operation> operations;
};

} // namespace merian
