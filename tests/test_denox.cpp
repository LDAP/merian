#include "graph_test.hpp"

#include "merian-graph/nodes/denox/denox_compiler.hpp"
#include "merian-graph/nodes/denox/dnx_model.hpp"
#include "merian-graph/nodes/denox/onnx.hpp"
#include "merian-graph/nodes/host_sink/host_image_sink.hpp"
#include "merian-graph/nodes/oidn/oidn_weights.hpp"

#include <filesystem>
#include <fstream>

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

class DenoxTest : public GraphTest {
  protected:
    static void SetUpTestSuite() {
        create_context("test-denox");
    }

    static GraphHandle load(const std::string& path) {
        GraphDescription description = color_to_sink();
        description.remove_connection("color", "sink", "src");
        description.add_node("Denox", "denox", {{"path", path}});
        description.add_connection("color", "denox", "out", "image");
        description.add_connection("denox", "sink", "halved", "src");
        return create_graph(description);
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
    EXPECT_FALSE(graph->find_node_for_identifier_and_type<Node>("denox:input"));
}

TEST_F(DenoxTest, RunsANetwork) {
    if (denox_find_executable().empty()) {
        GTEST_SKIP() << "denox not found";
    }
    const std::filesystem::path path =
        std::filesystem::temp_directory_path() / "merian_test_halving.onnx";
    std::ofstream(path, std::ios::binary) << halving_network();
    const GraphHandle graph = load(path.string());
    graph->node_set_properties("sink", {{"format", "R32G32B32A32Sfloat"}});
    const auto sink = graph->find_node_for_identifier_and_type<HostImageSink>("sink");
    sink->capture();
    run(graph);
    std::filesystem::remove(path);

    const auto captures = sink->get_all();
    ASSERT_FALSE(captures.empty());
    const std::array<float, 8> texels = read_texels(captures.back());
    for (uint32_t pixel = 0; pixel < 2; pixel++) {
        EXPECT_NEAR(texels[(pixel * 4) + 0], 0.125, 1e-3);
        EXPECT_NEAR(texels[(pixel * 4) + 1], 0.25, 1e-3);
        EXPECT_NEAR(texels[(pixel * 4) + 2], 0.375, 1e-3);
    }
}

#endif
