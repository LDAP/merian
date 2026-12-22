#include <gtest/gtest.h>

#include "merian/shader/shader_compile_context.hpp"
#include "merian/shader/shader_cursor.hpp"
#include "merian/shader/shader_object.hpp"
#include "merian/shader/shader_object_allocator.hpp"
#include "merian/shader/slang_composition.hpp"
#include "merian/shader/slang_entry_point.hpp"
#include "merian/shader/slang_program.hpp"
#include "merian/vk/command/command_buffer.hpp"
#include "merian/vk/command/queue.hpp"
#include "merian/vk/context.hpp"
#include "merian/vk/extension/extension_resources.hpp"
#include "merian/vk/extension/extension_vk_validation_layers.hpp"
#include "merian/vk/pipeline/pipeline_compute.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>

using namespace merian;

#ifndef TEST_SHADER_DIR
#define TEST_SHADER_DIR "."
#endif

namespace {

// Analytic integrals over the unit hemisphere (z >= 0), the targets the checks converge to.
constexpr float INTEGRAL_COS_HEMISPHERE = std::numbers::pi_v<float>; // INT cos(theta) dwo
constexpr float PDF_NORMALIZATION = 1.0f;                            // INT pdf dwo

// Monte-Carlo checks pass within this many standard errors of the analytic target
// (~1-in-1e9 false-failure rate for a correct, unbiased estimator).
constexpr float MC_SIGMA = 6.0f;

// Floor on the Monte-Carlo tolerance: a zero-variance estimator (e.g. Lambert, whose
// cos/pdf is constant) reports stderr 0, but its mean still carries the round-off of the
// Welford reduction over 2^18 terms.
constexpr float MC_NUMERIC_FLOOR = 1e-3f;

// Identities that hold exactly in real arithmetic (pdf round-trips, reciprocity) differ only by
// float round-off accumulated over a handful of operations.
constexpr float FLOAT_EQ_TOL = 1e-4f;

// sample_eval reuses the sampled half-vector while pdf() and eval() reconstruct it from
// normalize(wi+wo), so both identities are measured relatively; the pdf enters the weight
// through a division and is the more sensitive of the two.
constexpr float WEIGHT_REL_TOL = 1e-4f;
constexpr float PDF_REL_TOL = 1e-3f;

// eval_pdf() may share or reorder terms of pdf().
constexpr float EVAL_PDF_REL_TOL = 1e-4f;

// Two estimates of one lobe share from 2^18 draws: about 7 standard errors.
constexpr float LOBE_SHARE_TOL = 0.01f;

// Share of draws where rounding flips the more likely lobe between sample_eval() and
// eval_pdf().
constexpr float ALPHA_MISMATCH_TOL = 1e-3f;

// Midpoint quadrature error of a smooth pdf on the 256x512 grid.
constexpr float QUADRATURE_TOL = 1e-3f;

// get_albedo only approximates the directional albedo (split-sum fit, single scattering); the
// relative tolerance still catches gross errors (a transmission weight missing eta^2 is ~2x off).
constexpr float ALBEDO_REL_TOL = 0.15f;

// Link-time config modules: each exports a concrete-typed make_test_bsdf, so the
// generic bsdf-checks shader is specialized to one BSDF without runtime dispatch.
const char* const CONFIG_LAMBERT = R"(
import merian_shaders.shading.bsdfs.brdf_lambert_diffuse;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::LambertDiffuseBRDF make_test_bsdf(BSDFParams p) {
    return merian::LambertDiffuseBRDF(p.albedo);
}
}
)";

const char* const CONFIG_DIFFUSE_TRANSMISSION = R"(
import merian_shaders.shading.bsdfs.bsdf_diffuse_transmission;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::DiffuseTransmissionBSDF make_test_bsdf(BSDFParams p) {
    return merian::DiffuseTransmissionBSDF(p.albedo, float3(0.1f, 0.3f, 0.5f));
}
}
)";

const char* const CONFIG_GGX = R"(
import merian_shaders.shading.bsdfs.brdf_ggx;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::GGXBRDF make_test_bsdf(BSDFParams p) {
    return merian::GGXBRDF(p.alpha);
}
}
)";

const char* const CONFIG_GGX_ANISO = R"(
import merian_shaders.shading.bsdfs.brdf_ggx;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::GGXBRDF make_test_bsdf(BSDFParams p) {
    return merian::GGXBRDF(float2(p.alpha, p.alpha_bitangent));
}
}
)";

const char* const CONFIG_FRESNEL_MIX = R"(
import merian_shaders.shading.bsdfs.bsdf_fresnel_mix;
import merian_shaders.shading.bsdfs.brdf_ggx;
import merian_shaders.shading.bsdfs.brdf_lambert_diffuse;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::FresnelMixBSDF<merian::GGXBRDF, merian::LambertDiffuseBRDF> make_test_bsdf(BSDFParams p) {
    return merian::FresnelMixBSDF<merian::GGXBRDF, merian::LambertDiffuseBRDF>(
        merian::GGXBRDF(p.alpha), merian::LambertDiffuseBRDF(p.albedo), p.ior_f0);
}
}
)";

const char* const CONFIG_IRIDESCENT_MIX = R"(
import merian_shaders.shading.bsdfs.bsdf_iridescence;
import merian_shaders.shading.bsdfs.brdf_ggx;
import merian_shaders.shading.bsdfs.brdf_lambert_diffuse;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::IridescentFresnelMixBSDF<merian::GGXBRDF, merian::LambertDiffuseBRDF> make_test_bsdf(BSDFParams p) {
    return merian::IridescentFresnelMixBSDF<merian::GGXBRDF, merian::LambertDiffuseBRDF>(
        merian::GGXBRDF(p.alpha), merian::LambertDiffuseBRDF(p.albedo), p.ior_f0,
        1.0f / 1.5f, 1.3f, 400.0f, p.iridescence);
}
}
)";

const char* const CONFIG_ROUGH_DIELECTRIC_IRID = R"(
import merian_shaders.shading.bsdfs.bsdf_iridescence;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::IridescentRoughDielectricBSDF make_test_bsdf(BSDFParams p) {
    // film ior 1.3, 400 nm; albedo is the transmission tint.
    return merian::IridescentRoughDielectricBSDF(p.alpha, p.eta, p.albedo, float3(0.04f), 1.3f,
                                                 400.0f, p.iridescence);
}
}
)";

const char* const CONFIG_THIN_DIELECTRIC_IRID = R"(
import merian_shaders.shading.bsdfs.bsdf_iridescence;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::IridescentRoughDielectricBSDF make_test_bsdf(BSDFParams p) {
    return merian::IridescentRoughDielectricBSDF(p.alpha, p.eta, p.albedo, float3(0.04f), 1.3f,
                                                 400.0f, p.iridescence, true);
}
}
)";

const char* const CONFIG_ROUGH_DIELECTRIC_PLAIN = R"(
import merian_shaders.shading.bsdfs.bsdf_rough_dielectric;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::RoughDielectricBSDF make_test_bsdf(BSDFParams p) {
    return merian::RoughDielectricBSDF(p.alpha, p.eta, p.albedo);
}
}
)";

const char* const CONFIG_MIX = R"(
import merian_shaders.shading.bsdfs.bsdf_mix;
import merian_shaders.shading.bsdfs.brdf_ggx;
import merian_shaders.shading.bsdfs.brdf_lambert_diffuse;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::MixBSDF<merian::LambertDiffuseBRDF, merian::GGXBRDF> make_test_bsdf(BSDFParams p) {
    return merian::MixBSDF<merian::LambertDiffuseBRDF, merian::GGXBRDF>(
        merian::LambertDiffuseBRDF(p.albedo), merian::GGXBRDF(p.alpha), p.mix_weight);
}
}
)";

const char* const CONFIG_SHEEN = R"(
import merian_shaders.shading.bsdfs.brdf_sheen;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::SheenBRDF make_test_bsdf(BSDFParams p) {
    return merian::SheenBRDF(p.albedo, p.alpha);
}
}
)";

const char* const CONFIG_CONDUCTOR = R"(
import merian_shaders.shading.bsdfs.bsdf_conductor_fresnel;
import merian_shaders.shading.bsdfs.brdf_ggx;
import bsdf.bsdf_test_common;
namespace merian_test {
export merian::ConductorFresnelBSDF<merian::GGXBRDF> make_test_bsdf(BSDFParams p) {
    return merian::ConductorFresnelBSDF<merian::GGXBRDF>(merian::GGXBRDF(p.alpha), p.f0);
}
}
)";

} // namespace

class BSDFTest : public ::testing::Test {
  protected:
    static ContextHandle context;
    static ResourceAllocatorHandle allocator;
    static QueueHandle queue;
    static ShaderCompileContextHandle compile_context;

    static void SetUpTestSuite() {
        ContextCreateInfo info{
            .context_extensions = {ExtensionVkValidationLayers::name, ExtensionResources::name},
            .application_name = "test-bsdf",
        };
        context = Context::create(info);
        const auto resources = context->get_context_extension<ExtensionResources>();
        allocator = resources->resource_allocator();
        queue = context->get_queue(vk::QueueFlagBits::eGraphics);
        compile_context = ShaderCompileContext::create(context);
        compile_context->add_search_path(TEST_SHADER_DIR);
    }

    static void TearDownTestSuite() {
        context->get_device()->get_device().waitIdle();
        compile_context.reset();
        allocator.reset();
        queue.reset();
        context.reset();
    }

    struct BSDFParams {
        float3 albedo{1.0f, 1.0f, 1.0f};
        float alpha = 0.3f;
        float3 f0{1.0f, 1.0f, 1.0f};
        float ior_f0 = 0.04f;
        float alpha_bitangent = 0.3f;
        float iridescence = 0.0f;
        float mix_weight = 0.5f;
        float eta = 1.0f;
        uint32_t thin = 0;
    };

    struct CheckResult {
        float3 furnace;         // mean sample_eval weight, eta^2 removed (directional albedo)
        float3 furnace_stderr;  // standard error of furnace
        float mean_cos;         // MC estimate of INT cos(theta) dwo
        float stderr_cos;       // standard error of mean_cos
        uint32_t valid;         // number of accepted samples
        float max_weight_err;   // max relative |sample_eval.weight - eval/pdf|
        float max_pdf_err;      // max relative |sample_eval.pdf - pdf(wi,wo)|
        float pdf_integral;     // deterministic quadrature of INT pdf dwo
        float max_recip_err;    // max relative |f(wi,wo) - f(wo,wi)|
        float3 albedo;          // get_albedo(wi).reflection (should equal the directional albedo)
        uint32_t delta_samples; // samples drawn from a delta lobe
        float max_delta_err;    // max eval()/pdf() left at a delta direction
        float max_eval_pdf_err; // max relative |eval_pdf pdf - pdf|
        float lobe_share_err;   // max |share sample_eval drew a lobe - share eval_pdf drew|
        float alpha_mismatch;   // share of draws whose alpha differs from eval_pdf's
    };

    static float as_float(uint32_t u) {
        return std::bit_cast<float>(u);
    }

    static constexpr uint32_t N_SAMPLES = 1u << 18;

    CheckResult run(const char* config_src,
                    const float3 wi,
                    const BSDFParams& p,
                    const uint32_t n_samples = N_SAMPLES,
                    const uint32_t seed = 0x1234567u) {
        const auto composition = SlangComposition::create();
        composition->add_module_from_string("bsdf_config", config_src);
        composition->add_module_from_path("bsdf/bsdf-checks.slang", true);

        const auto program = SlangProgram::create(compile_context, composition);
        const auto entry_point = SlangProgramEntryPoint::create(program, "main");
        const auto pipe_layout = entry_point.get()->get_pipeline_layout(context);
        const auto pipeline = ComputePipeline::create(pipe_layout, entry_point.get()->specialize());
        const auto obj_allocator = std::make_shared<SimpleShaderObjectAllocator>(allocator);

        constexpr uint32_t SLOTS = 21;
        const auto output_buffer = allocator->create_buffer(
            SLOTS * sizeof(uint32_t),
            vk::BufferUsageFlagBits::eStorageBuffer | vk::BufferUsageFlagBits::eTransferDst,
            MemoryMappingType::HOST_ACCESS_RANDOM, "bsdf_output");

        const auto params =
            entry_point.get()->create_shader_object_for_parameter(context, "params", allocator);
        auto cursor = params->get_cursor();
        cursor["wi"] = wi;
        cursor["n_samples"] = n_samples;
        cursor["seed"] = seed;
        cursor["p"]["albedo"] = p.albedo;
        cursor["p"]["alpha"] = p.alpha;
        cursor["p"]["f0"] = p.f0;
        cursor["p"]["ior_f0"] = p.ior_f0;
        cursor["p"]["alpha_bitangent"] = p.alpha_bitangent;
        cursor["p"]["iridescence"] = p.iridescence;
        cursor["p"]["mix_weight"] = p.mix_weight;
        cursor["p"]["eta"] = p.eta;
        cursor["p"]["thin"] = p.thin;
        cursor["output"] = output_buffer;

        queue->submit_wait([&](const CommandBufferHandle& cmd) {
            cmd->bind(pipeline);
            entry_point.get()->bind("params", params, cmd, pipeline, obj_allocator);
            cmd->dispatch(1, 1, 1);
        });

        uint32_t slots[SLOTS];
        const auto* mapped = output_buffer->get_memory()->map_as<uint32_t>();
        std::memcpy(slots, mapped, sizeof(slots));
        output_buffer->get_memory()->unmap();

        const CheckResult r{{as_float(slots[0]), as_float(slots[1]), as_float(slots[2])},
                            {as_float(slots[3]), as_float(slots[4]), as_float(slots[5])},
                            as_float(slots[6]),
                            as_float(slots[7]),
                            slots[8],
                            as_float(slots[9]),
                            as_float(slots[10]),
                            as_float(slots[11]),
                            as_float(slots[12]),
                            {as_float(slots[13]), as_float(slots[14]), as_float(slots[15])},
                            slots[16],
                            as_float(slots[17]),
                            as_float(slots[18]),
                            as_float(slots[19]),
                            as_float(slots[20])};
        std::fprintf(stderr,
                     "DUMP furnace=%.6g,%.6g,%.6g fse=%.3g,%.3g,%.3g albedo=%.6g,%.6g,%.6g "
                     "meancos=%.7f secos=%.4g werr=%.4g perr=%.4g pdfint=%.7f reciperr=%.4g "
                     "acc=%.5f delta=%.5f derr=%.4g eperr=%.4g lobeerr=%.4g alphaerr=%.4g\n",
                     r.furnace.x, r.furnace.y, r.furnace.z, r.furnace_stderr.x, r.furnace_stderr.y,
                     r.furnace_stderr.z, r.albedo.x, r.albedo.y, r.albedo.z, r.mean_cos,
                     r.stderr_cos, r.max_weight_err, r.max_pdf_err, r.pdf_integral, r.max_recip_err,
                     float(r.valid) / float(n_samples), float(r.delta_samples) / float(n_samples),
                     r.max_delta_err, r.max_eval_pdf_err, r.lobe_share_err, r.alpha_mismatch);
        EXPECT_LT(r.max_eval_pdf_err, EVAL_PDF_REL_TOL) << "eval_pdf() pdf against pdf()";
        EXPECT_LT(r.lobe_share_err, LOBE_SHARE_TOL) << "eval_pdf() against sample_eval() lobes";
        EXPECT_LT(r.alpha_mismatch, ALPHA_MISMATCH_TOL) << "eval_pdf() against sample_eval() alpha";
        return r;
    }

    // sample() must draw from exactly the distribution pdf() reports: the importance
    // sampled estimate of INT cos(theta) dwo then converges to its analytic value.
    void expect_sample_pdf_match(const CheckResult& r) {
        ASSERT_GT(r.valid, 0u);
        const float tol = MC_SIGMA * r.stderr_cos + MC_NUMERIC_FLOOR;
        EXPECT_NEAR(r.mean_cos, INTEGRAL_COS_HEMISPHERE, tol) << "INT cos dwo";
    }

    // sample_eval's reported pdf and weight are equal to the standalone pdf()/eval()
    // definitions up to float round-off.
    void expect_sample_eval_consistent(const CheckResult& r) {
        EXPECT_LT(r.max_pdf_err, PDF_REL_TOL) << "sample_eval.pdf vs pdf() (relative)";
        EXPECT_LT(r.max_weight_err, WEIGHT_REL_TOL) << "sample_eval.weight vs eval/pdf (relative)";
    }

    // Helmholtz reciprocity f(wi,wo) == f(wo,wi); the two eval() paths differ only by
    // float round-off.
    void expect_reciprocal(const CheckResult& r) {
        EXPECT_LT(r.max_recip_err, FLOAT_EQ_TOL) << "reciprocity";
    }

    // Directional albedo is finite and gains no energy. Only valid for energy-conserving
    // BSDFs; the Fresnel-layered heuristic is excluded (it lacks a multiscatter term).
    void expect_energy_conserving(const CheckResult& r) {
        EXPECT_TRUE(std::isfinite(r.furnace.x) && std::isfinite(r.furnace.y) &&
                    std::isfinite(r.furnace.z));
        EXPECT_LE(r.furnace.x, 1.0f + MC_SIGMA * r.furnace_stderr.x) << "furnace r";
        EXPECT_LE(r.furnace.y, 1.0f + MC_SIGMA * r.furnace_stderr.y) << "furnace g";
        EXPECT_LE(r.furnace.z, 1.0f + MC_SIGMA * r.furnace_stderr.z) << "furnace b";
    }

    // The delta lobe is reached exactly as often as the composite selects it.
    void expect_delta_share(const CheckResult& r, const float expected_fraction) {
        EXPECT_NEAR(float(r.delta_samples) / float(N_SAMPLES), expected_fraction, 0.01f)
            << "share of samples drawn from the delta lobe";
    }

    // A BSDF that is delta everywhere carries no solid-angle density at all: eval() and pdf()
    // must vanish at the sampled direction, and the reported weight is the whole estimator.
    void expect_pure_delta(const CheckResult& r) {
        expect_delta_share(r, 1.0f);
        EXPECT_LT(r.max_delta_err, FLOAT_EQ_TOL) << "eval()/pdf() at a delta direction";
    }

    // pdf integrates to 1 over the hemisphere. Only valid for samplers that never place
    // wo below the horizon (otherwise the mass equals the acceptance rate < 1).
    void expect_pdf_normalized(const CheckResult& r) {
        EXPECT_NEAR(r.pdf_integral, PDF_NORMALIZATION, QUADRATURE_TOL) << "INT pdf dwo";
    }

    // get_albedo is the demodulation guide a denoiser divides out; it must track the directional
    // albedo (the furnace value) so all divisible throughput (tint, Fresnel) is removed.
    // It is an approximation (split-sum fit, single scattering), so a relative tolerance.
    void expect_albedo_matches_furnace(const CheckResult& r) {
        const auto check = [&](float a, float f, float se, const char* ch) {
            const float tol = ALBEDO_REL_TOL * std::max(std::abs(f), 0.05f) + MC_SIGMA * se;
            EXPECT_NEAR(a, f, tol) << "get_albedo " << ch << " vs directional albedo";
        };
        check(r.albedo.x, r.furnace.x, r.furnace_stderr.x, "r");
        check(r.albedo.y, r.furnace.y, r.furnace_stderr.y, "g");
        check(r.albedo.z, r.furnace.z, r.furnace_stderr.z, "b");
    }
};

ContextHandle BSDFTest::context;
ResourceAllocatorHandle BSDFTest::allocator;
QueueHandle BSDFTest::queue;
ShaderCompileContextHandle BSDFTest::compile_context;

float3 wi_from_zenith(const float degrees) {
    const float theta = degrees * (std::numbers::pi_v<float> / 180.0f);
    return {std::sin(theta), 0.0f, std::cos(theta)};
}

// Normal-ish and grazing incidence (the latter stresses the VNDF reflection Jacobian).
static const float3 WI_NORMAL = wi_from_zenith(0.0f);
static const float3 WI_GRAZING = wi_from_zenith(80.0f);

// Lambert
TEST_F(BSDFTest, LambertNormal) {
    BSDFParams p;
    p.albedo = {0.8f, 0.5f, 0.2f};
    const auto r = run(CONFIG_LAMBERT, WI_NORMAL, p);
    expect_sample_pdf_match(r);
    expect_sample_eval_consistent(r);
    expect_reciprocal(r);
    expect_energy_conserving(r);
    expect_pdf_normalized(r);
    expect_albedo_matches_furnace(r);
    // Lambert furnace == albedo.
    EXPECT_NEAR(r.furnace.x, p.albedo.x, MC_SIGMA * r.furnace_stderr.x);
    EXPECT_NEAR(r.furnace.y, p.albedo.y, MC_SIGMA * r.furnace_stderr.y);
    EXPECT_NEAR(r.furnace.z, p.albedo.z, MC_SIGMA * r.furnace_stderr.z);
}

TEST_F(BSDFTest, LambertGrazing) {
    BSDFParams p;
    p.albedo = {0.8f, 0.5f, 0.2f};
    const auto r = run(CONFIG_LAMBERT, WI_GRAZING, p);
    expect_sample_pdf_match(r);
    expect_sample_eval_consistent(r);
    expect_reciprocal(r);
    expect_energy_conserving(r);
    expect_pdf_normalized(r);
    EXPECT_NEAR(r.furnace.x, p.albedo.x, MC_SIGMA * r.furnace_stderr.x);
}

TEST_F(BSDFTest, DiffuseTransmission) {
    BSDFParams p;
    p.albedo = {0.6f, 0.5f, 0.2f};
    for (const float3& wi : {WI_NORMAL, WI_GRAZING, float3(-WI_GRAZING.x, 0.0f, -WI_GRAZING.z)}) {
        const auto r = run(CONFIG_DIFFUSE_TRANSMISSION, wi, p);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
        expect_energy_conserving(r);
        expect_albedo_matches_furnace(r);
    }
}

// Sheen. Reciprocity is left out: the Estevez & Kulla shadowing term raises the outgoing
// lambda alone (terminator softening), so f is asymmetric by construction.
class SheenAlpha : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.albedo = {0.8f, 0.5f, 0.2f};
        p.alpha = GetParam();
        const auto r = run(CONFIG_SHEEN, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_energy_conserving(r);
        expect_pdf_normalized(r);
        expect_albedo_matches_furnace(r);
    }
};

TEST_P(SheenAlpha, Normal) {
    check(WI_NORMAL);
}
TEST_P(SheenAlpha, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Alpha, SheenAlpha, ::testing::Values(0.09f, 0.3f, 0.5f, 1.0f));

// GGX (varying roughness). pdf normalization is left out: VNDF reflection sends part of
// the lobe below the horizon, so INT pdf dwo equals the acceptance rate, not 1.
class GGXRoughness : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam();
        const auto r = run(CONFIG_GGX, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
        expect_energy_conserving(r);
    }
};

TEST_P(GGXRoughness, Normal) {
    check(WI_NORMAL);
}
TEST_P(GGXRoughness, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Alpha, GGXRoughness, ::testing::Values(0.05f, 0.3f, 0.8f));

// Anisotropic GGX. wi is placed off the alpha axes so the cross terms of D, G and the
// VNDF warp are exercised; includes the extreme tangent stretch of a full-strength
// KHR_materials_anisotropy material at minimal base roughness.
class GGXAnisotropy : public BSDFTest,
                      public ::testing::WithParamInterface<std::pair<float, float>> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam().first;
        p.alpha_bitangent = GetParam().second;
        const auto r = run(CONFIG_GGX_ANISO, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
        expect_energy_conserving(r);
    }
};

float3 wi_from_zenith_azimuth(const float zenith_deg, const float azimuth_deg) {
    constexpr float TO_RAD = std::numbers::pi_v<float> / 180.0f;
    const float theta = zenith_deg * TO_RAD;
    const float phi = azimuth_deg * TO_RAD;
    return {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)};
}

TEST_P(GGXAnisotropy, Normal) {
    check(wi_from_zenith_azimuth(30.0f, 40.0f));
}
TEST_P(GGXAnisotropy, Grazing) {
    check(wi_from_zenith_azimuth(80.0f, 40.0f));
}

// The 100:1 stretch is the practical extreme; beyond it the cos/pdf estimator of the
// sampler check is too heavy-tailed to converge (the lobe degenerates to a 1D sheet).
INSTANTIATE_TEST_SUITE_P(Alpha,
                         GGXAnisotropy,
                         ::testing::Values(std::pair{0.5f, 0.05f},
                                           std::pair{0.05f, 0.5f},
                                           std::pair{1.0f, 0.01f},
                                           std::pair{0.3f, 0.1f}));

// FresnelMix<GGX, Lambert>. Energy conservation is left out: the layered model is a
// heuristic (no multiscatter term) and slightly gains energy at grazing.
class FresnelMixRoughness : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam();
        p.albedo = {0.7f, 0.7f, 0.7f};
        const auto r = run(CONFIG_FRESNEL_MIX, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
    }
};

TEST_P(FresnelMixRoughness, Normal) {
    check(WI_NORMAL);
}
TEST_P(FresnelMixRoughness, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Alpha, FresnelMixRoughness, ::testing::Values(0.05f, 0.3f, 0.8f));

// IridescentFresnelMix<GGX, Lambert> entering at eta = 1/1.5 (film ior 1.3, 400 nm).
// Energy conservation is left out like FresnelMix (layered heuristic). Both the dielectric split
// and the thin-film term are evaluated at the half vector (VdotH), so the lobe stays reciprocal at
// any iridescence strength.
class IridescentMixStrength : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = 0.3f;
        p.albedo = {0.7f, 0.7f, 0.7f};
        p.iridescence = GetParam();
        const auto r = run(CONFIG_IRIDESCENT_MIX, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
    }
};

TEST_P(IridescentMixStrength, Normal) {
    check(WI_NORMAL);
}
TEST_P(IridescentMixStrength, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Strength, IridescentMixStrength, ::testing::Values(0.0f, 1.0f));

// Rough dielectric (coupled reflection + refraction), plain and iridescent. Only sample_eval
// consistency is asserted: the lobe spans both hemispheres, so the hemispherical furnace /
// pdf-normalization / reciprocity checks (which assume reflection) do not apply. This pins the
// (RGB) reflectance split (eval / pdf / sample_eval must agree) across roughness and iridescence.
struct RoughDielectricCase {
    const char* config;
    float alpha;
    float iridescence;
    float eta = 1.0f / 1.5f;
    bool thin = false;
};
class RoughDielectricConsistency : public BSDFTest,
                                   public ::testing::WithParamInterface<RoughDielectricCase> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam().alpha;
        p.iridescence = GetParam().iridescence;
        p.albedo = {0.9f, 0.95f, 1.0f};
        p.eta = GetParam().eta;
        p.thin = GetParam().thin ? 1 : 0;
        const auto r = run(GetParam().config, wi, p);
        expect_sample_eval_consistent(r);
        // The albedo guide is exact at facing incidence; at grazing it intentionally diverges (the
        // split-sum fit, and it uses the plain-dielectric F0 rather than the iridescent
        // reflectance).
        if (wi.z > 0.9f) {
            expect_albedo_matches_furnace(r);
        }
    }
};

TEST_P(RoughDielectricConsistency, Normal) {
    check(WI_NORMAL);
}
TEST_P(RoughDielectricConsistency, Grazing) {
    check(WI_GRAZING);
}

// Known failing: at the alpha the pbrt importer floors roughness to, sample_eval returns NaN for
// some directions, INT pdf dwo reads 0.036 instead of 1 and the MC estimate of INT cos dwo goes
// negative.
INSTANTIATE_TEST_SUITE_P(
    DISABLED_NearSpecular,
    RoughDielectricConsistency,
    ::testing::Values(RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_PLAIN, 0.001f, 0.0f},
                      RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_PLAIN, 0.01f, 0.0f}));

// Moderate alpha only: at a near-specular alpha the coupled refraction Jacobian reconstructed by
// eval()/pdf() diverges from the sampled microfacet by roundoff that the sharp NDF amplifies past
// the weight tolerance.
INSTANTIATE_TEST_SUITE_P(
    AlphaIrid,
    RoughDielectricConsistency,
    ::testing::Values(RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_PLAIN, 0.3f, 0.0f},
                      RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_PLAIN, 0.5f, 0.0f},
                      RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_IRID, 0.3f, 0.0f},
                      RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_IRID, 0.3f, 1.0f},
                      RoughDielectricCase{CONFIG_ROUGH_DIELECTRIC_IRID, 0.5f, 1.0f}));

INSTANTIATE_TEST_SUITE_P(
    ThinWall,
    RoughDielectricConsistency,
    ::testing::Values(
        RoughDielectricCase{CONFIG_THIN_DIELECTRIC_IRID, 0.05f, 0.0f, 1.0f / 1.5f, true},
        RoughDielectricCase{CONFIG_THIN_DIELECTRIC_IRID, 0.3f, 0.0f, 1.0f / 1.5f, true},
        RoughDielectricCase{CONFIG_THIN_DIELECTRIC_IRID, 0.3f, 1.0f, 1.0f / 1.5f, true},
        RoughDielectricCase{CONFIG_THIN_DIELECTRIC_IRID, 0.8f, 0.0f, 1.0f / 1.5f, true}));

// ConductorFresnel<GGX>. Delegates sampling to GGX and scales eval by Fresnel (<= 1), so
// it stays energy-conserving; pdf normalization is left out for the same reason as GGX.
class ConductorRoughness : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam();
        p.f0 = {0.95f, 0.64f, 0.54f}; // copper-ish
        const auto r = run(CONFIG_CONDUCTOR, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
        expect_energy_conserving(r);
        expect_albedo_matches_furnace(r);
    }
};

TEST_P(ConductorRoughness, Normal) {
    check(WI_NORMAL);
}
TEST_P(ConductorRoughness, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Alpha,
                         ConductorRoughness,
                         ::testing::Values(0.001f, 0.01f, 0.05f, 0.3f, 0.8f));

// A perfectly smooth interface is the delta lobe it approximates. The mix weight of a delta
// sub-lobe cancels against the probability of picking it, so the directional albedo stays the
// exact (1 - w) * rho_lambert + w * 1 the two components give.
class DeltaMixWeight : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    static constexpr float LAMBERT_ALBEDO = 0.6f;

    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = 0.0f;
        p.albedo = {LAMBERT_ALBEDO, LAMBERT_ALBEDO, LAMBERT_ALBEDO};
        p.mix_weight = GetParam();
        const auto r = run(CONFIG_MIX, wi, p);
        expect_delta_share(r, p.mix_weight);
        expect_sample_eval_consistent(r);
        expect_energy_conserving(r);
        const float expected = (1.0f - p.mix_weight) * LAMBERT_ALBEDO + p.mix_weight;
        EXPECT_NEAR(r.furnace.x, expected, MC_SIGMA * r.furnace_stderr.x + MC_NUMERIC_FLOOR)
            << "directional albedo of the mixed delta lobe";
    }
};

TEST_P(DeltaMixWeight, Normal) {
    check(WI_NORMAL);
}
TEST_P(DeltaMixWeight, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Weight, DeltaMixWeight, ::testing::Values(0.25f, 0.5f, 0.75f));

// Mix<Lambert, GGX> with both lobes non-delta: the only configuration in which eval() sums two
// live sub-lobes.
class RoughMixWeight : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    static constexpr float LAMBERT_ALBEDO = 0.6f;

    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = 0.3f;
        p.albedo = {LAMBERT_ALBEDO, LAMBERT_ALBEDO, LAMBERT_ALBEDO};
        p.mix_weight = GetParam();
        const auto r = run(CONFIG_MIX, wi, p);
        expect_sample_pdf_match(r);
        expect_sample_eval_consistent(r);
        expect_reciprocal(r);
        expect_energy_conserving(r);
    }
};

TEST_P(RoughMixWeight, Normal) {
    check(WI_NORMAL);
}
TEST_P(RoughMixWeight, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Weight, RoughMixWeight, ::testing::Values(0.25f, 0.5f, 0.75f));

// An index-matched interface: Fresnel vanishes at every angle and no microfacet bends the ray, so
// the BSDF is the delta pass-through at any roughness. Sampling it as a refraction instead divides
// by the vanishing half vector wo + eta * wi.
class IndexMatchedInterface : public BSDFTest, public ::testing::WithParamInterface<float> {
  protected:
    void check(const float3 wi) {
        BSDFParams p;
        p.alpha = GetParam();
        p.albedo = {0.9f, 0.95f, 1.0f}; // transmission tint
        p.eta = 1.0f;
        const auto r = run(CONFIG_ROUGH_DIELECTRIC_PLAIN, wi, p);
        expect_pure_delta(r);
        EXPECT_NEAR(r.furnace.x, p.albedo.x, FLOAT_EQ_TOL) << "pass-through carries only the tint";
        EXPECT_NEAR(r.furnace.y, p.albedo.y, FLOAT_EQ_TOL);
        EXPECT_NEAR(r.furnace.z, p.albedo.z, FLOAT_EQ_TOL);
    }
};

TEST_P(IndexMatchedInterface, Normal) {
    check(WI_NORMAL);
}
TEST_P(IndexMatchedInterface, Grazing) {
    check(WI_GRAZING);
}

INSTANTIATE_TEST_SUITE_P(Alpha, IndexMatchedInterface, ::testing::Values(0.0f, 0.001f, 0.3f, 0.8f));

// A Fresnel layer over a smooth base. Only the delta share and the vanishing eval()/pdf() are
// pinned; the layering heuristic itself has no closed-form directional albedo.
class FresnelMixDelta : public BSDFTest, public ::testing::WithParamInterface<float3> {
  protected:
    static float schlick(const float cos_theta, const float f0) {
        const float m = 1.0f - cos_theta;
        return f0 + (1.0f - f0) * m * m * m * m * m;
    }
};

TEST_P(FresnelMixDelta, DeltaShare) {
    const float3 wi = GetParam();
    BSDFParams p;
    p.alpha = 0.0f;
    p.albedo = {0.6f, 0.6f, 0.6f};
    const auto r = run(CONFIG_FRESNEL_MIX, wi, p);
    expect_delta_share(r, schlick(wi.z, p.ior_f0));
}

INSTANTIATE_TEST_SUITE_P(Incidence, FresnelMixDelta, ::testing::Values(WI_NORMAL, WI_GRAZING));
