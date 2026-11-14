import merian_shaders.shading.bsdfs.bsdf;
import merian_shaders.utils.fresnel;
import merian_shaders.utils.math;

namespace merian {

// delta reflection / refraction
struct SmoothDielectricBSDF : BSDF {
    float eta; // relative index of refraction, incident / transmitted
    float3 transmission_color;

    __init(const float eta, const float3 transmission_color) {
        this.eta = eta;
        this.transmission_color = transmission_color;
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return none;
        }
        if (rng.next_float() < fresnel_dielectric(wi.z, eta)) {
            return reflect_z(wi);
        }
        const float3 wt = refract(-wi, float3(0.0f, 0.0f, 1.0f), eta);
        return all(wt == float3(0.0f)) ? reflect_z(wi) : wt;
    }

    float pdf(const float3 wi, const float3 wo) {
        return 0.0f;
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        return ShadingFunctionEval(float3(0.0f), 0.0f);
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return none;
        }
        // the pdf of a delta lobe is the discrete probability of picking it
        const float R = fresnel_dielectric(wi.z, eta);
        if (rng.next_float() < R) {
            return ShadingFunctionSample(reflect_z(wi), R, float3(1.0f), BSDFLobe::DeltaReflection);
        }
        const float3 wt = refract(-wi, float3(0.0f, 0.0f, 1.0f), eta);
        if (all(wt == float3(0.0f))) {
            return ShadingFunctionSample(reflect_z(wi), 1.0f, float3(1.0f),
                                         BSDFLobe::DeltaReflection); // total internal reflection
        }
        return ShadingFunctionSample(wt, 1.0f - R, pow2(eta) * transmission_color,
                                     BSDFLobe::DeltaTransmission);
    }

    Albedo get_albedo(const float3 wi) {
        const float3 f0 = float3(pow2((1.0f - eta) / (1.0f + eta)));
        const float3 spec = fresnel_schlick(wi.z, f0);
        return Albedo::specular_only(spec + (1.0f - spec) * transmission_color);
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return fresnel_schlick(wi.z, F0);
    }

    property float effective_alpha {
        get {
            return 0.0f;
        }
    }

    property float specular_alpha {
        get {
            return 0.0f;
        }
    }

    uint get_lobe_types() {
        return uint(BSDFLobe::DeltaReflection) | uint(BSDFLobe::DeltaTransmission);
    }
}

} // namespace merian
