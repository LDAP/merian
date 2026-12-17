#include "graph_test.hpp"

#include "merian-graph/nodes/denox/denox_compiler.hpp"
#include "merian-graph/nodes/denox/dnx_model.hpp"
#include "merian-graph/nodes/denox/onnx.hpp"
#include "merian-graph/nodes/host_sink/host_buffer_sink.hpp"
#include "merian-graph/nodes/host_source/host_buffer_source.hpp"
#include "merian-graph/nodes/oidn/oidn_weights.hpp"
#include "merian/utils/bitpacking.hpp"

#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>

using namespace merian;
using json = nlohmann::json;

namespace {

// Multiplies a three channel image with 0.5.
std::string halving_network() {
    constexpr uint16_t HALF_0_5 = 0x3800;
    std::array<uint16_t, 3 * 3 * 3 * 3> weights{};
    for (uint32_t channel = 0; channel < 3; channel++) {
        weights[(((channel * 3) + channel) * 9) + 4] = HALF_0_5;
    }
    const std::array<uint16_t, 3> bias{};

    ONNXWriter onnx;
    onnx.add_input("image", 3);
    onnx.add_output("halved", 3);
    onnx.add_initializer("weights", ONNXWriter::DataType::Float16, {3, 3, 3, 3},
                         {reinterpret_cast<const char*>(weights.data()), sizeof(weights)});
    onnx.add_initializer("bias", ONNXWriter::DataType::Float16, {3},
                         {reinterpret_cast<const char*>(bias.data()), sizeof(bias)});
    onnx.add_node("Conv", {"image", "weights", "bias"}, "halved",
                  {ONNXWriter::Attribute::integer("group", 1),
                   ONNXWriter::Attribute::list("pads", {1, 1, 1, 1}),
                   ONNXWriter::Attribute::text("auto_pad", "NOTSET"),
                   ONNXWriter::Attribute::list("strides", {1, 1}),
                   ONNXWriter::Attribute::list("dilations", {1, 1})});
    return onnx.finish();
}

// Halves two three channel images independently.
std::string two_halving_network() {
    constexpr uint16_t HALF_0_5 = 0x3800;
    std::array<uint16_t, 3 * 3 * 3 * 3> weights{};
    for (uint32_t channel = 0; channel < 3; channel++) {
        weights[(((channel * 3) + channel) * 9) + 4] = HALF_0_5;
    }
    const std::array<uint16_t, 3> bias{};

    ONNXWriter onnx;
    onnx.add_input("a", 3);
    onnx.add_input("b", 3);
    onnx.add_output("halved_a", 3);
    onnx.add_output("halved_b", 3);
    onnx.add_initializer("weights", ONNXWriter::DataType::Float16, {3, 3, 3, 3},
                         {reinterpret_cast<const char*>(weights.data()), sizeof(weights)});
    onnx.add_initializer("bias", ONNXWriter::DataType::Float16, {3},
                         {reinterpret_cast<const char*>(bias.data()), sizeof(bias)});
    for (const std::string input : {"a", "b"}) {
        onnx.add_node("Conv", {input, "weights", "bias"}, "halved_" + input,
                      {ONNXWriter::Attribute::integer("group", 1),
                       ONNXWriter::Attribute::list("pads", {1, 1, 1, 1}),
                       ONNXWriter::Attribute::text("auto_pad", "NOTSET"),
                       ONNXWriter::Attribute::list("strides", {1, 1}),
                       ONNXWriter::Attribute::list("dilations", {1, 1})});
    }
    return onnx.finish();
}

class DenoxTest : public GraphTest {
  protected:
    static void SetUpTestSuite() {
        create_context("test-denox");
    }

    static GraphHandle load(const std::string& path) {
        GraphDescription description;
        description.add_node("Host Buffer Source", "source");
        description.add_node("Denox", "denox", {{"path", path}});
        description.add_node("Host Buffer Sink", "sink");
        description.add_connection("source", "denox", "out", "image");
        description.add_connection("denox", "sink", "halved", "src");
        return create_graph(description);
    }

    // Uploads value(i) for element i of a three channel tensor.
    static void upload(const GraphHandle& graph,
                       const std::string& source,
                       const vk::Extent2D extent,
                       const std::function<float(uint32_t)>& value) {
        const TensorInfo tensor{.width = extent.width, .height = extent.height, .channels = 3};
        graph->find_node_for_identifier_and_type<HostBufferSource>(source)->upload(
            tensor, [&](void* data) {
                for (uint32_t i = 0; i < tensor.get_size() / sizeof(uint16_t); i++) {
                    static_cast<uint16_t*>(data)[i] = float_to_half(value(i));
                }
            });
    }

    static std::vector<float> read(const HostBufferSink::Capture& capture) {
        const MemoryAllocationHandle& memory = capture.copy.memory;
        std::vector<uint16_t> halves(capture.copy.size / sizeof(uint16_t));
        memory->invalidate();
        std::memcpy(halves.data(), memory->map(), halves.size() * sizeof(uint16_t));
        memory->unmap();
        std::vector<float> values;
        for (const uint16_t half : halves) {
            values.push_back(half_to_float(half));
        }
        return values;
    }

    static std::filesystem::path write(const std::string& name, const std::string& onnx) {
        const std::filesystem::path path = std::filesystem::temp_directory_path() / name;
        std::ofstream(path, std::ios::binary) << onnx;
        return path;
    }
};

} // namespace

TEST(ONNX, ReadsTheInterfaceOfAWrittenModel) {
    const ONNXInterface tensors = onnx_read_interface(halving_network());
    EXPECT_EQ(tensors.inputs, std::vector<std::string>{"image"});
    EXPECT_EQ(tensors.outputs, std::vector<std::string>{"halved"});
}

TEST(ONNX, RejectsOtherFiles) {
    EXPECT_THROW(onnx_read_interface("not a model"), std::runtime_error);
    EXPECT_THROW(onnx_read_interface(""), std::runtime_error);
    EXPECT_THROW(oidn_weights_to_onnx("no weights"), std::runtime_error);
    EXPECT_THROW(DNXModel::create(std::make_shared<StringBlob>("not a model")), std::runtime_error);
}

#ifdef MERIAN_DENOX_ENABLED

TEST_F(DenoxTest, MissingFileDisablesTheNode) {
    const GraphHandle graph = load("missing.onnx");
    run(graph);
    EXPECT_EQ(graph->node_get_state("denox"), NodeState::ERRORED);
}

TEST_F(DenoxTest, RunsANetwork) {
    if (denox_find_executable().empty()) {
        GTEST_SKIP() << "denox not found";
    }
    const std::filesystem::path path = write("merian_test_halving.onnx", halving_network());
    const GraphHandle graph = load(path.string());
    upload(graph, "source", {2, 1}, [](const uint32_t i) { return 0.25F * static_cast<float>(i); });
    const auto sink = graph->find_node_for_identifier_and_type<HostBufferSink>("sink");
    sink->capture();
    run(graph);
    std::filesystem::remove(path);

    const auto captures = sink->get_all();
    ASSERT_FALSE(captures.empty());
    const std::vector<float> halved = read(captures.back());
    ASSERT_GE(halved.size(), 6);
    for (uint32_t i = 0; i < 6; i++) {
        EXPECT_NEAR(halved[i], 0.125 * i, 1e-3);
    }
}

TEST_F(DenoxTest, RunsANetworkWithTwoInputs) {
    if (denox_find_executable().empty()) {
        GTEST_SKIP() << "denox not found";
    }
    const std::filesystem::path path = write("merian_test_two_halving.onnx", two_halving_network());
    GraphDescription description;
    description.add_node("Host Buffer Source", "a");
    description.add_node("Host Buffer Source", "b");
    description.add_node("Denox", "denox", {{"path", path.string()}});
    description.add_node("Host Buffer Sink", "sink_a");
    description.add_node("Host Buffer Sink", "sink_b");
    description.add_connection("a", "denox", "out", "a");
    description.add_connection("b", "denox", "out", "b");
    description.add_connection("denox", "sink_a", "halved_a", "src");
    description.add_connection("denox", "sink_b", "halved_b", "src");
    const GraphHandle graph = create_graph(description);

    // the second pair of extents reconnects with both inputs changed
    for (const auto& [extent_a, extent_b] : {std::pair{vk::Extent2D{2, 1}, vk::Extent2D{3, 2}},
                                             std::pair{vk::Extent2D{4, 3}, vk::Extent2D{1, 1}}}) {
        upload(graph, "a", extent_a, [](const uint32_t i) { return static_cast<float>(i); });
        upload(graph, "b", extent_b, [](const uint32_t i) { return static_cast<float>(i) + 1; });
        for (const std::string sink : {"sink_a", "sink_b"}) {
            graph->find_node_for_identifier_and_type<HostBufferSink>(sink)->capture();
        }
        run(graph);
        for (const auto& [sink, extent, first] :
             {std::tuple{"sink_a", extent_a, 0.0}, std::tuple{"sink_b", extent_b, 1.0}}) {
            const auto captures =
                graph->find_node_for_identifier_and_type<HostBufferSink>(sink)->get_all();
            ASSERT_FALSE(captures.empty()) << sink;
            const std::vector<float> halved = read(captures.back());
            ASSERT_EQ(halved.size(), extent.width * extent.height * 3) << sink;
            for (uint32_t i = 0; i < halved.size(); i++) {
                EXPECT_NEAR(halved[i], 0.5 * (first + i), 1e-2) << sink << " " << i;
            }
        }
    }
    std::filesystem::remove(path);
}

#endif
