import merian_shaders.shading.bsdfs.bsdf;

namespace merian {

// Scales a BSDF by a constant color.
struct TintBSDF<Base : BSDF> : BSDF {
    Base base;
    float3 tint;

    __init(Base base, float3 tint) {
        this.base = base;
        this.tint = tint;
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        return base.sample(wi, rng);
    }

    float pdf(const float3 wi, const float3 wo) {
        return base.pdf(wi, wo);
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        ShadingFunctionEval e = base.eval_pdf(wi, wo, rng);
        e.f *= tint;
        return e;
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        if (let s = base.sample_eval(wi, rng)) {
            return ShadingFunctionSample(s.wo, s.pdf, tint * s.weight, s.lobe, s.alpha);
        }
        return none;
    }

    Albedo get_albedo(const float3 wi) {
        return base.get_albedo(wi).scaled(tint);
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return tint * base.get_preintegrated_specular(F0, wi);
    }

    property float effective_alpha {
        get {
            return base.effective_alpha;
        }
    }

    property float specular_alpha {
        get {
            return base.specular_alpha;
        }
    }

    uint get_lobe_types() {
        return base.get_lobe_types();
    }
}

} // namespace merian
