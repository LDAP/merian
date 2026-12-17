#include "merian-graph/nodes/denox/dnx_model.hpp"

#include <fmt/format.h>

#include <algorithm>
#include <cstring>
#include <stdexcept>

#ifdef MERIAN_DENOX_ENABLED
#include "dnx_generated.h"
#endif

namespace merian {

#ifdef MERIAN_DENOX_ENABLED

namespace {

namespace dnx = denox::dnx;

DNXModel::Size read_size(const dnx::ScalarSource type, const void* source) {
    if (source == nullptr) {
        return {};
    }
    if (type == dnx::ScalarSource_symbolic) {
        return {true, static_cast<const dnx::SymRef*>(source)->sid()};
    }
    if (type != dnx::ScalarSource_literal) {
        throw std::runtime_error{"unknown size"};
    }
    const auto* literal = static_cast<const dnx::ScalarLiteral*>(source);
    const auto read = [&]<typename T>(T value) {
        if (literal->bytes() == nullptr || literal->bytes()->size() < sizeof(T)) {
            throw std::runtime_error{"truncated literal"};
        }
        std::memcpy(&value, literal->bytes()->data(), sizeof(T));
        return DNXModel::Size{false, static_cast<int64_t>(value)};
    };
    switch (literal->dtype()) {
    case dnx::ScalarType_I16:
        return read(int16_t{});
    case dnx::ScalarType_U16:
        return read(uint16_t{});
    case dnx::ScalarType_I32:
        return read(int32_t{});
    case dnx::ScalarType_U32:
        return read(uint32_t{});
    case dnx::ScalarType_I64:
        return read(int64_t{});
    case dnx::ScalarType_U64:
        return read(uint64_t{});
    default:
        throw std::runtime_error{"size is not an integer"};
    }
}

uint32_t integer_size(const dnx::ScalarType type) {
    switch (type) {
    case dnx::ScalarType_I16:
    case dnx::ScalarType_U16:
        return 2;
    case dnx::ScalarType_I32:
    case dnx::ScalarType_U32:
        return 4;
    case dnx::ScalarType_I64:
    case dnx::ScalarType_U64:
        return 8;
    default:
        throw std::runtime_error{"push constant is not an integer"};
    }
}

TensorFormat read_format(const dnx::TensorFormat format) {
    switch (format) {
    case dnx::TensorFormat_SSBO_HWC:
        return TensorFormat::HWC;
    case dnx::TensorFormat_SSBO_CHW:
        return TensorFormat::CHW;
    case dnx::TensorFormat_SSBO_CHWC8:
        return TensorFormat::CHWC8;
    default:
        throw std::runtime_error{
            fmt::format("tensors in {} are not supported", dnx::EnumNameTensorFormat(format))};
    }
}

TensorType read_type(const dnx::ScalarType type) {
    switch (type) {
    case dnx::ScalarType_F16:
        return TensorType::F16;
    case dnx::ScalarType_F32:
        return TensorType::F32;
    default:
        throw std::runtime_error{
            fmt::format("unsupported tensor type {}", dnx::EnumNameScalarType(type))};
    }
}

template <typename T> const T& required(const T* field, const char* name) {
    if (field == nullptr) {
        throw std::runtime_error{fmt::format("{} missing", name)};
    }
    return *field;
}

std::string to_string(const flatbuffers::String* string) {
    return string == nullptr ? "" : string->str();
}

} // namespace

DNXModelHandle DNXModel::create(const BlobHandle& blob) {
    flatbuffers::Verifier verifier(blob->get_data<uint8_t>(), blob->get_size());
    if (!dnx::VerifyModelBuffer(verifier)) {
        throw std::runtime_error{"not a DNX model"};
    }
    const dnx::Model& source = *dnx::GetModel(blob->get_data());
    const auto model = std::make_shared<DNXModel>();
    model->dnx = blob;
    if (source.required_features() != nullptr) {
        for (const auto feature : *source.required_features()) {
            if (feature != dnx::RuntimeFeature_CooperativeMatrix) {
                throw std::runtime_error{"unknown required feature"};
            }
            model->cooperative_matrix = true;
        }
    }

    std::size_t value_count = 0;
    if (const dnx::SymIR* symbolic = source.sym_ir()) {
        model->variable_count = symbolic->var_count();
        value_count = model->variable_count;
        if (symbolic->ops() != nullptr) {
            value_count += symbolic->ops()->size();
        }
    }
    const auto size_of = [&](const dnx::ScalarSource type, const void* scalar) {
        const Size size = read_size(type, scalar);
        if (size.symbolic && static_cast<std::size_t>(size.value) >= value_count) {
            throw std::runtime_error{"size of an unknown value"};
        }
        return size;
    };

    for (const dnx::Buffer* buffer : required(source.buffers(), "buffers")) {
        model->buffer_sizes.push_back(size_of(buffer->size_type(), buffer->size()));
    }

    // weights need none
    std::vector<uint32_t> unformatted;
    for (const dnx::Tensor* entry : required(source.tensors(), "tensors")) {
        Tensor& tensor = model->tensors.emplace_back();
        tensor.buffer = entry->buffer();
        tensor.offset = size_of(entry->offset_type(), entry->offset());
        tensor.size = size_of(entry->size_type(), entry->size());
        const dnx::TensorInfo* info = entry->info();
        if (info == nullptr || info->format() == dnx::TensorFormat_UNKNOWN) {
            unformatted.push_back(static_cast<uint32_t>(model->tensors.size() - 1));
        }
        if (info != nullptr) {
            if (info->storage() != dnx::TensorStorage_StorageBuffer) {
                throw std::runtime_error{"tensors in images are not supported"};
            }
            tensor.name = to_string(info->name());
            if (info->format() != dnx::TensorFormat_UNKNOWN) {
                tensor.format = read_format(info->format());
                tensor.type = read_type(info->type());
            }
            tensor.width = size_of(info->width_type(), info->width());
            tensor.height = size_of(info->height_type(), info->height());
            tensor.channels = size_of(info->channels_type(), info->channels());
        }
        if (tensor.buffer >= model->buffer_sizes.size()) {
            throw std::runtime_error{"tensor in an unknown buffer"};
        }
    }

    if (source.initializers() != nullptr) {
        for (const dnx::TensorInitializer* initializer : *source.initializers()) {
            if (initializer->tensor() >= model->tensors.size()) {
                throw std::runtime_error{"weights of an unknown tensor"};
            }
            Tensor& tensor = model->tensors[initializer->tensor()];
            const auto& data = required(initializer->data(), "weights");
            tensor.data = data.data();
            tensor.data_size = data.size();
        }
    }
    for (const uint32_t index : unformatted) {
        if (model->tensors[index].data == nullptr) {
            throw std::runtime_error{fmt::format("tensor {} has no format", index)};
        }
    }

    const auto& shaders = required(source.shader_binaries(), "shaders");
    for (const dnx::ComputeDispatch* entry : required(source.dispatches(), "dispatches")) {
        Dispatch& dispatch = model->dispatches.emplace_back();
        dispatch.name = entry->info() == nullptr ? "" : to_string(entry->info()->name());
        dispatch.entry_point = required(entry->entry_point(), "entry point").str();
        if (entry->binary_id() >= shaders.size()) {
            throw std::runtime_error{"dispatch with an unknown shader"};
        }
        const auto& spirv = required(shaders.Get(entry->binary_id())->spirv(), "SPIR-V");
        dispatch.spirv = spirv.data();
        dispatch.spirv_size = spirv.size() * sizeof(uint32_t);
        if (entry->requirements() != nullptr) {
            dispatch.subgroup_size = entry->requirements()->fixed_subgroup_size();
        }
        dispatch.group_count = {
            size_of(entry->workgroup_count_x_type(), entry->workgroup_count_x()),
            size_of(entry->workgroup_count_y_type(), entry->workgroup_count_y()),
            size_of(entry->workgroup_count_z_type(), entry->workgroup_count_z()),
        };

        if (const dnx::PushConstant* push_constant = entry->push_constant()) {
            dispatch.push_constant_size = push_constant->size();
            if (push_constant->fields() != nullptr) {
                for (const dnx::PushConstantField* field : *push_constant->fields()) {
                    const PushConstant& constant = dispatch.push_constants.emplace_back(
                        PushConstant{field->offset(), integer_size(field->dtype()),
                                     size_of(field->source_type(), field->source())});
                    if (constant.size > dispatch.push_constant_size ||
                        constant.offset > dispatch.push_constant_size - constant.size) {
                        throw std::runtime_error{"push constant out of range"};
                    }
                }
            }
        }

        const auto& sets = required(entry->bindings(), "bindings");
        if (sets.size() != 1 || sets.Get(0)->set() != 0) {
            throw std::runtime_error{"only descriptor set 0 is supported"};
        }
        for (const dnx::DescriptorBinding* binding :
             required(sets.Get(0)->bindings(), "bindings")) {
            if (binding->tensor() >= model->tensors.size()) {
                throw std::runtime_error{"binding of an unknown tensor"};
            }
            dispatch.bindings.push_back({binding->binding(), binding->tensor(),
                                         binding->access() != dnx::Access_WriteOnly,
                                         binding->access() != dnx::Access_ReadOnly});
        }
    }

    for (const uint32_t input : required(source.inputs(), "inputs")) {
        if (input >= model->tensors.size()) {
            throw std::runtime_error{"unknown input tensor"};
        }
        model->inputs.push_back(input);
    }
    for (const uint32_t output : required(source.outputs(), "outputs")) {
        if (output >= model->tensors.size()) {
            throw std::runtime_error{"unknown output tensor"};
        }
        model->outputs.push_back(output);
    }

    if (const dnx::SymIR* symbolic = source.sym_ir()) {
        if (symbolic->ops() != nullptr) {
            for (const dnx::SymIROp* op : *symbolic->ops()) {
                const auto code = static_cast<uint32_t>(op->opcode());
                const bool constant_lhs = (code & dnx::SymIROpCode_LHSC) != 0;
                const bool constant_rhs = (code & dnx::SymIROpCode_RHSC) != 0;
                const uint32_t kind = code & ~(dnx::SymIROpCode_LHSC | dnx::SymIROpCode_RHSC);
                if (kind < dnx::SymIROpCode_ADD || kind > dnx::SymIROpCode_MAX) {
                    throw std::runtime_error{"unknown symbolic operation"};
                }
                // operations use the values before them
                const std::size_t known = model->variable_count + model->operations.size();
                if ((!constant_lhs && static_cast<std::size_t>(op->lhs()) >= known) ||
                    (!constant_rhs && static_cast<std::size_t>(op->rhs()) >= known)) {
                    throw std::runtime_error{"operation on an unknown value"};
                }
                model->operations.push_back({static_cast<Op>(kind - dnx::SymIROpCode_ADD),
                                             {!constant_lhs, op->lhs()},
                                             {!constant_rhs, op->rhs()}});
            }
        }
    }
    return model;
}

#else

DNXModelHandle DNXModel::create([[maybe_unused]] const BlobHandle& dnx) {
    throw std::runtime_error{"merian was built without denox support"};
}

#endif

std::vector<int64_t> DNXModel::evaluate(const std::vector<vk::Extent2D>& input_extents) const {
    std::vector<int64_t> values(variable_count, 0);
    values.reserve(variable_count + operations.size());

    const auto assign = [&](const Size& size, const uint32_t extent) {
        if (size.symbolic && static_cast<std::size_t>(size.value) < variable_count) {
            int64_t& value = values[static_cast<std::size_t>(size.value)];
            if (value != 0 && value != extent) {
                throw std::runtime_error{"the inputs need equal extents"};
            }
            value = extent;
        } else if (!size.symbolic && size.value != extent) {
            throw std::runtime_error{fmt::format(
                "the network was exported for a size of {}, not {}", size.value, extent)};
        }
    };
    for (std::size_t i = 0; i < inputs.size(); i++) {
        const Tensor& tensor = tensors[inputs[i]];
        assign(tensor.width, input_extents.at(i).width);
        assign(tensor.height, input_extents.at(i).height);
    }

    for (const Operation& operation : operations) {
        const int64_t lhs = operation.lhs(values);
        const int64_t rhs = operation.rhs(values);
        if ((operation.op == Op::Div || operation.op == Op::Mod) && rhs == 0) {
            throw std::runtime_error{"division by zero in the network's sizes"};
        }
        switch (operation.op) {
        case Op::Add:
            values.push_back(lhs + rhs);
            break;
        case Op::Sub:
            values.push_back(lhs - rhs);
            break;
        case Op::Mul:
            values.push_back(lhs * rhs);
            break;
        case Op::Div:
            values.push_back(lhs / rhs);
            break;
        case Op::Mod:
            // not negative
            values.push_back(((lhs % rhs) + rhs) % rhs);
            break;
        case Op::Min:
            values.push_back(std::min(lhs, rhs));
            break;
        case Op::Max:
            values.push_back(std::max(lhs, rhs));
            break;
        }
    }
    return values;
}

} // namespace merian
