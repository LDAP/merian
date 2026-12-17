#include "merian-graph/nodes/oidn/oidn_weights.hpp"
#include "merian-graph/nodes/denox/onnx.hpp"

#include <fmt/format.h>

#include <array>
#include <bit>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace merian {

namespace {

using Attribute = ONNXWriter::Attribute;

struct Tensor {
    std::vector<int64_t> shape;
    std::string_view data;
};

// The tensor archive format of Open Image Denoise:
// https://github.com/RenderKit/oidn/blob/master/core/tza.cpp
class TZAReader {
  public:
    static std::unordered_map<std::string, Tensor> read(const std::string_view tza) {
        constexpr uint16_t MAGIC = 0x41D7;
        constexpr uint8_t MAJOR_VERSION = 2;

        static_assert(std::endian::native == std::endian::little);
        TZAReader reader{tza};
        if (reader.next<uint16_t>() != MAGIC || reader.next<uint8_t>() != MAJOR_VERSION) {
            throw std::runtime_error{"no weights of Open Image Denoise 2"};
        }
        reader.next<uint8_t>(); // minor version
        reader.offset = reader.next<uint64_t>();

        std::unordered_map<std::string, Tensor> tensors;
        const uint32_t count = reader.next<uint32_t>();
        for (uint32_t i = 0; i < count; i++) {
            const std::string name{reader.bytes(reader.next<uint16_t>())};
            const uint8_t dimensions = reader.next<uint8_t>();
            Tensor tensor;
            int64_t size = sizeof(uint16_t);
            for (uint8_t dimension = 0; dimension < dimensions; dimension++) {
                tensor.shape.push_back(reader.next<uint32_t>());
                size *= tensor.shape.back();
            }
            const std::string_view layout = reader.bytes(dimensions);
            if (reader.next<char>() != 'h' || (layout != "x" && layout != "oihw")) {
                throw std::runtime_error{fmt::format("unsupported tensor {}", name)};
            }
            tensor.data =
                TZAReader{tza, reader.next<uint64_t>()}.bytes(static_cast<std::size_t>(size));
            tensors.emplace(name, std::move(tensor));
        }
        return tensors;
    }

  private:
    explicit TZAReader(const std::string_view tza, const std::size_t offset = 0)
        : tza(tza), offset(offset) {}

    std::string_view bytes(const std::size_t size) {
        if (offset > tza.size() || size > tza.size() - offset) {
            throw std::runtime_error{"truncated weights"};
        }
        const std::string_view bytes = tza.substr(offset, size);
        offset += size;
        return bytes;
    }

    template <typename T> T next() {
        T value;
        std::memcpy(&value, bytes(sizeof(T)).data(), sizeof(T));
        return value;
    }

    const std::string_view tza;
    std::size_t offset;
};

class UNetBuilder {
  public:
    explicit UNetBuilder(const std::string_view tza) : weights(TZAReader::read(tza)) {}

    // Pads to a multiple of 16, which the levels of the network need.
    std::string input(const std::string& first_layer) {
        onnx.add_input(OIDN_INPUT, weight(first_layer).shape[1]);
        onnx.add_initializer("alignment", 16);
        onnx.add_initializer("negative", -1);
        onnx.add_initializer("flat", std::vector<int64_t>{-1});
        onnx.add_initializer("zero", std::vector<int64_t>{0});
        onnx.add_initializer("one", std::vector<int64_t>{1});
        std::vector<std::string> pads(6, "zero");
        for (const auto& [axis, name] : AXES) {
            onnx.add_initializer(name + "_axis", std::vector<int64_t>{axis});
            onnx.add_node("Shape", {OIDN_INPUT}, name,
                          {Attribute::integer("start", axis), Attribute::integer("end", axis + 1)});
            onnx.add_node("Squeeze", {name}, name + "_scalar");
            onnx.add_node("Mod", {name + "_scalar", "alignment"}, name + "_remainder");
            onnx.add_node("Mul", {"negative", name + "_remainder"}, name + "_negative");
            onnx.add_node("Add", {"alignment", name + "_negative"}, name + "_missing");
            onnx.add_node("Mod", {name + "_missing", "alignment"}, name + "_pad");
            onnx.add_node("Reshape", {name + "_pad", "flat"}, name + "_pad_flat");
            pads.push_back(name + "_pad_flat");
        }
        onnx.add_node("Concat", pads, "pads", {Attribute::integer("axis", 0)});
        onnx.add_node("Pad", {OIDN_INPUT, "pads"}, "padded", {Attribute::text("mode", "edge")});

        const std::array<float, 4> scales = {1.f, 1.f, 2.f, 2.f};
        onnx.add_initializer("upsample_scales", ONNXWriter::DataType::Float32, {4},
                             {reinterpret_cast<const char*>(scales.data()), sizeof(scales)});
        return "padded";
    }

    std::string convolution(const std::string& layer, const std::string& source) {
        for (const char* const suffix : {".weight", ".bias"}) {
            const Tensor& tensor = weight(layer, suffix);
            onnx.add_initializer(layer + suffix, ONNXWriter::DataType::Float16, tensor.shape,
                                 tensor.data);
        }
        onnx.add_node("Conv", {source, layer + ".weight", layer + ".bias"}, layer,
                      {Attribute::integer("group", 1), Attribute::list("pads", {1, 1, 1, 1}),
                       Attribute::text("auto_pad", "NOTSET"), Attribute::list("strides", {1, 1}),
                       Attribute::list("dilations", {1, 1})});
        return layer;
    }

    std::string convolution_relu(const std::string& layer, const std::string& source) {
        onnx.add_node("Relu", {convolution(layer, source)}, layer + "_relu");
        return layer + "_relu";
    }

    std::string pool(const std::string& source) {
        onnx.add_node("MaxPool", {source}, source + "_pool",
                      {Attribute::integer("storage_order", 0), Attribute::list("dilations", {1, 1}),
                       Attribute::integer("ceil_mode", 0), Attribute::list("pads", {0, 0, 0, 0}),
                       Attribute::text("auto_pad", "NOTSET"), Attribute::list("strides", {2, 2}),
                       Attribute::list("kernel_shape", {2, 2})});
        return source + "_pool";
    }

    std::string upsample_concat(const std::string& source, const std::string& skip) {
        onnx.add_node("Resize", {source, "", "upsample_scales"}, source + "_upsampled",
                      {Attribute::text("nearest_mode", "floor"),
                       Attribute::text("coordinate_transformation_mode", "asymmetric"),
                       Attribute::text("mode", "nearest")});
        onnx.add_node("Concat", {source + "_upsampled", skip}, source + "_concat",
                      {Attribute::integer("axis", 1)});
        return source + "_concat";
    }

    // Removes the padding.
    void output(std::string source, const std::string& last_layer) {
        onnx.add_output(OIDN_OUTPUT, weight(last_layer).shape[0]);
        for (const auto& [axis, name] : AXES) {
            const std::string result = axis == AXES.back().first ? OIDN_OUTPUT : name + "_cropped";
            onnx.add_node("Slice", {source, "zero", name, name + "_axis", "one"}, result);
            source = result;
        }
    }

    std::string finish() const {
        return onnx.finish();
    }

  private:
    const Tensor& weight(const std::string& layer, const std::string& suffix = ".weight") const {
        const auto it = weights.find(layer + suffix);
        if (it == weights.end()) {
            throw std::runtime_error{fmt::format("the weights miss {}{}", layer, suffix)};
        }
        return it->second;
    }

    inline static const std::array<std::pair<int64_t, std::string>, 2> AXES = {
        {{2, "height"}, {3, "width"}}};

    const std::unordered_map<std::string, Tensor> weights;
    ONNXWriter onnx;
};

// https://github.com/RenderKit/oidn/blob/master/training/model.py

std::string build_unet(UNetBuilder& net) {
    const std::string input = net.input("enc_conv0");
    std::string x = net.convolution_relu("enc_conv0", input);
    const std::string pool1 = net.pool(net.convolution_relu("enc_conv1", x));
    const std::string pool2 = net.pool(net.convolution_relu("enc_conv2", pool1));
    const std::string pool3 = net.pool(net.convolution_relu("enc_conv3", pool2));
    x = net.pool(net.convolution_relu("enc_conv4", pool3));
    x = net.convolution_relu("enc_conv5a", x);
    x = net.convolution_relu("enc_conv5b", x);
    uint32_t level = 4;
    for (const std::string& skip : {pool3, pool2, pool1, input}) {
        x = net.upsample_concat(x, skip);
        x = net.convolution_relu(fmt::format("dec_conv{}a", level), x);
        x = net.convolution_relu(fmt::format("dec_conv{}b", level), x);
        level--;
    }
    net.output(net.convolution("dec_conv0", x), "dec_conv0");
    return net.finish();
}

} // namespace

std::string oidn_weights_to_onnx(const std::string_view tza) {
    UNetBuilder net(tza);
    return build_unet(net);
}

} // namespace merian
