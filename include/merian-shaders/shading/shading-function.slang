__exported import merian_shaders.utils.random;

namespace merian {

// Reflection and transmission occupy separate nibbles.
enum BSDFLobe : uint {
    None = 0x00,

    DiffuseReflection = 0x01,  // Lambertian / ideal-rough
    GlossyReflection = 0x02,   // microfacet
    DeltaReflection = 0x04,    // singular (perfect mirror)

    DiffuseTransmission = 0x10,
    GlossyTransmission = 0x20,
    DeltaTransmission = 0x40, // singular (perfect refraction)

    Reflection = 0x07,
    Transmission = 0x70,
    Delta = 0x44,
    NonDelta = 0x33,
    All = 0x77,
}

// The BSDF can scatter to the far side of the surface.
bool bsdf_is_transmissive(const uint lobes) {
    return (lobes & uint(BSDFLobe::Transmission)) != 0;
}

// Every lobe is singular, so no finite-density sampling strategy can hit this BSDF.
bool bsdf_is_delta_only(const uint lobes) {
    return lobes != 0 && (lobes & uint(BSDFLobe::NonDelta)) == 0;
}

// The sample came from a singular lobe, whichever side it scattered to.
bool bsdf_lobe_is_delta(const BSDFLobe lobe) {
    return (uint(lobe) & uint(BSDFLobe::Delta)) != 0;
}

// A sample from a BSDF or PhaseFunction.
struct ShadingFunctionSample {
    // the outgoing direction
    float3 wo;
    // probability density in solid angle
    float pdf;
    // sample weight, i.e. f(wi, wo) * dot(wo, n) / pdf = eval() / pdf().
    float3 weight;
    // the lobe this sample was drawn from
    BSDFLobe lobe;
    // GGX alpha of the lobe most likely to draw wo; diffuse 1, singular 0
    float alpha;

    __init(const float3 wo, const float pdf, const float3 weight) {
        this.wo = wo;
        this.pdf = pdf;
        this.weight = weight;
        this.lobe = BSDFLobe::GlossyReflection;
        this.alpha = 1.0f;
    }

    __init(const float3 wo, const float pdf, const float3 weight, const BSDFLobe lobe) {
        this.wo = wo;
        this.pdf = pdf;
        this.weight = weight;
        this.lobe = lobe;
        this.alpha = bsdf_lobe_is_delta(lobe) ? 0.0f : 1.0f;
    }

    __init(const float3 wo,
           const float pdf,
           const float3 weight,
           const BSDFLobe lobe,
           const float alpha) {
        this.wo = wo;
        this.pdf = pdf;
        this.weight = weight;
        this.lobe = lobe;
        this.alpha = alpha;
    }
}

// An evaluation of a BSDF or PhaseFunction.
struct ShadingFunctionEval {
    // f(wi, wo) * dot(wo, n)
    float3 f;
    // probability density in solid angle
    float pdf;
    // the part of pdf that diffuse lobes draw wo with, glossy lobes the rest
    float diffuse_pdf;
    // GGX alpha of the lobe most likely to draw wo; diffuse 1
    float alpha;

    __init(const float3 f, const float pdf, const float alpha = 1.0f) {
        this.f = f;
        this.pdf = pdf;
        this.diffuse_pdf = 0.0f;
        this.alpha = alpha;
    }

    static ShadingFunctionEval diffuse(const float3 f, const float pdf) {
        ShadingFunctionEval e = ShadingFunctionEval(f, pdf);
        e.diffuse_pdf = pdf;
        return e;
    }

    // The pdfs of drawing from `second` with probability `share` and from `first` otherwise.
    static ShadingFunctionEval mix(const float3 f,
                                   const ShadingFunctionEval first,
                                   const ShadingFunctionEval second,
                                   const float share) {
        ShadingFunctionEval e;
        e.f = f;
        e.pdf = lerp(first.pdf, second.pdf, share);
        e.diffuse_pdf = lerp(first.diffuse_pdf, second.diffuse_pdf, share);
        e.alpha = share * second.pdf > (1.0f - share) * first.pdf ? second.alpha : first.alpha;
        return e;
    }

    // The lobe wo comes from, drawn by the uniform u with the probability of coming from it.
    BSDFLobe draw_lobe(const float3 wi, const float3 wo, const float u) {
        const uint lobe =
            uint(u * pdf < diffuse_pdf ? BSDFLobe::DiffuseReflection : BSDFLobe::GlossyReflection);
        return BSDFLobe(wi.z * wo.z < 0.0f ? lobe << 4 : lobe);
    }
}

// Common base for BSDFs and PhaseFunctions.
interface ShadingFunction {

    /** Samples the ShadingFunction. BSDFs assume a local tangent space with n = (0, 0, 1), t = (1,
     * 0, 0), b = (0, 1, 0). The incident and outgoing direction point away from the shading
     * location.
     *
     * Returns an outgoing direction wo.
     */
    Optional<float3> sample(const float3 wi, inout RandomGenerator rng);

    // -----------------------------

    /** Evaluates the pdf of the ShadingFunction. BSDFs assume a local tangent space with n
     * = (0, 0, 1), t = (1, 0, 0), b = (0, 1, 0). The incident and outgoing direction point away
     * from the shading location.
     *
     *  Returns in solid angle.
     */
    float pdf(const float3 wi, const float3 wo);

    /** Evaluates the ShadingFunction and pdf(). BSDFs assume a local tangent space with n = (0, 0,
     * 1), t = (1, 0, 0), b = (0, 1, 0). The incident and outgoing direction point away from the
     * shading location.
     */
    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng);

    /** Samples and evaluates the ShadingFunction. BSDFs assume a local tangent space with n = (0,
     * 0, 1), t = (1, 0, 0), b = (0, 1, 0). The incident and outgoing direction point away from the
     * shading location.
     *
     */
    Optional<ShadingFunctionSample> sample_eval(const float3 wi, inout RandomGenerator rng) {
        if (let wo = sample(wi, rng)) {
            const ShadingFunctionEval e = eval_pdf(wi, wo, rng);
            return ShadingFunctionSample(wo, e.pdf, e.f / e.pdf, BSDFLobe::GlossyReflection,
                                         e.alpha);
        }
        return none;
    }

    float3 eval(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        return eval_pdf(wi, wo, rng).f;
    }
}

} // namespace merian
