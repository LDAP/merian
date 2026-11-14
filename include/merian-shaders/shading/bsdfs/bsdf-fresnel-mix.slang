import merian_shaders.shading.bsdfs.bsdf;
import merian_shaders.utils.fresnel;
import merian_shaders.utils.math;

namespace merian {

struct FresnelMixBSDF<Layer : BSDF, Base : BSDF> : BSDF {
    Layer layer;
    Base base;
    float ior_f0;
    float weight;

    __init(Layer layer, Base base, float ior_f0, float weight = 1.0f) {
        this.layer = layer;
        this.base = base;
        this.ior_f0 = ior_f0;
        this.weight = weight;
    }

    float layer_share(const float cos_theta) {
        return weight * fresnel_schlick(cos_theta, ior_f0);
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        const float F_wi = layer_share(abs(wi.z));
        // a transmitted direction has no half vector with wi, so mix by the incidence angle
        const float F = wi.z * wo.z > 0.0f ? layer_share(dot(wi, normalize(wi + wo))) : F_wi;
        const ShadingFunctionEval base_e = base.eval_pdf(wi, wo, rng);
        ShadingFunctionEval layer_e = ShadingFunctionEval(float3(0.0f), 0.0f);
        if (weight > 0.0f) {
            layer_e = layer.eval_pdf(wi, wo, rng);
        }
        return ShadingFunctionEval::mix(lerp(base_e.f, layer_e.f, F), base_e, layer_e, F_wi);
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        if (weight > 0.0f && rng.next_float() < layer_share(abs(wi.z))) {
            return layer.sample(wi, rng);
        }
        return base.sample(wi, rng);
    }

    float pdf(const float3 wi, const float3 wo) {
        const float layer_pdf = weight > 0.0f ? layer.pdf(wi, wo) : 0.0f;
        return lerp(base.pdf(wi, wo), layer_pdf, layer_share(abs(wi.z)));
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        const float F = layer_share(abs(wi.z));
        const bool take_layer = weight > 0.0f && rng.next_float() < F;
        Optional<ShadingFunctionSample> sub =
            take_layer ? layer.sample_eval(wi, rng) : base.sample_eval(wi, rng);
        if (let s = sub) {
            // The Fresnel cancels against the probability of having picked that lobe.
            if (weight <= 0.0f || bsdf_lobe_is_delta(s.lobe)) {
                return ShadingFunctionSample(s.wo, (take_layer ? F : 1.0f - F) * s.pdf, s.weight,
                                             s.lobe, s.alpha);
            }
            const ShadingFunctionEval e = eval_pdf(wi, s.wo, rng);
            return ShadingFunctionSample(s.wo, e.pdf, e.f / e.pdf, s.lobe, e.alpha);
        }
        return none;
    }

    Albedo get_albedo(const float3 wi) {
        const float3 spec = weight * layer.get_preintegrated_specular(float3(ior_f0), wi);
        const Albedo transmitted = base.get_albedo(wi).scaled(1.0f - spec);
        return Albedo(transmitted.diffuse, transmitted.specular + spec);
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return lerp(base.get_preintegrated_specular(F0, wi),
                    layer.get_preintegrated_specular(F0, wi), weight);
    }

    // Weighted RMS, by the share of the response the layer takes at normal incidence.
    property float effective_alpha {
        get {
            return sqrt(lerp(pow2(base.effective_alpha), pow2(layer.effective_alpha),
                             weight * ior_f0));
        }
    }

    property float specular_alpha {
        get {
            return sqrt(lerp(pow2(base.specular_alpha), pow2(layer.specular_alpha), weight));
        }
    }

    uint get_lobe_types() {
        uint lobes = base.get_lobe_types();
        if (weight > 0.0f) {
            lobes |= layer.get_lobe_types();
        }
        return lobes;
    }
}

} // namespace merian
