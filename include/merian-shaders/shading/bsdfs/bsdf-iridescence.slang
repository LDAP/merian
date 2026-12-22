#include "merian-shaders/utils/math-constants.slangh"

import merian_shaders.shading.bsdfs.bsdf;
import merian_shaders.shading.bsdfs.brdf_ggx;
import merian_shaders.utils.fresnel;
import merian_shaders.utils.math;

namespace merian {

// Conductor specular layer; its Fresnel blends Schlick with thin-film reflectance by `iridescence`.
struct IridescentConductorBSDF<Inner : BSDF> : BSDF {
    Inner bsdf;
    float3 f0;
    float film_ior;
    float thickness;
    float iridescence;

    __init(Inner bsdf, float3 f0, float film_ior, float thickness, float iridescence) {
        this.bsdf = bsdf;
        this.f0 = f0;
        this.film_ior = film_ior;
        this.thickness = thickness;
        this.iridescence = iridescence;
    }

    // Both Schlick and the thin-film reflectance at the microfacet angle (VdotH); the thin-film
    // replaces the microfacet Fresnel term, per Belcour & Barla's microfacet model.
    float3 fresnel(const float vdoth) {
        const float3 schlick = fresnel_schlick(vdoth, f0);
        // No film: plain Fresnel; also folds the thin-film term away when iridescence is constant
        // 0.
        if (iridescence <= 0.0f) {
            return schlick;
        }
        return lerp(schlick, fresnel_iridescent(1.0f, film_ior, f0, thickness, vdoth), iridescence);
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        return bsdf.sample(wi, rng);
    }

    float pdf(const float3 wi, const float3 wo) {
        return bsdf.pdf(wi, wo);
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        ShadingFunctionEval e = bsdf.eval_pdf(wi, wo, rng);
        // opposite hemispheres have no half vector, and a conductor does not transmit
        if (min(wi.z, wo.z) < BSDF_MIN_COS_THETA) {
            e.f = float3(0.0f);
            return e;
        }
        e.f *= fresnel(dot(wi, normalize(wi + wo)));
        return e;
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        if (let s = bsdf.sample_eval(wi, rng)) {
            ShadingFunctionSample r = s;
            const float3 h = normalize(wi + r.wo);
            r.weight *= fresnel(dot(wi, h));
            return r;
        }
        return none;
    }

    Albedo get_albedo(const float3 wi) {
        const float3 spec = bsdf.get_preintegrated_specular(f0, wi);
        if (iridescence <= 0.0f) {
            return Albedo::specular_only(spec);
        }
        return Albedo::specular_only(spec * fresnel(wi.z) / max(fresnel_schlick(wi.z, f0), 1e-4f));
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return bsdf.get_preintegrated_specular(F0, wi);
    }

    property float effective_alpha {
        get {
            return bsdf.effective_alpha;
        }
    }

    property float specular_alpha {
        get {
            return bsdf.specular_alpha;
        }
    }

    uint get_lobe_types() {
        return bsdf.get_lobe_types();
    }
}

// Specular reflection layered over a diffuse/transmission base. The reflect/transmit split uses the
// full (TIR-aware) dielectric Fresnel; `iridescence` blends the split towards the thin-film
// reflectance via the glTF rgb_mix. Evaluated at the microfacet angle (VdotH).
struct IridescentFresnelMixBSDF<Layer : BSDF, Base : BSDF> : BSDF {
    Layer layer; // specular (top)
    Base base;   // diffuse / transmission (bottom)
    float ior_f0;
    float eta; // relative index of refraction (incident / transmitted)
    float film_ior;
    float thickness;
    float iridescence;

    __init(Layer layer,
           Base base,
           float ior_f0,
           float eta,
           float film_ior,
           float thickness,
           float iridescence) {
        this.layer = layer;
        this.base = base;
        this.ior_f0 = ior_f0;
        this.eta = eta;
        this.film_ior = film_ior;
        this.thickness = thickness;
        this.iridescence = iridescence;
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return ShadingFunctionEval(float3(0.0f), 0.0f);
        }
        const ShadingFunctionEval base_e = base.eval_pdf(wi, wo, rng);
        const ShadingFunctionEval layer_e = layer.eval_pdf(wi, wo, rng);

        // Reflect/transmit split at the microfacet angle (VdotH); the full dielectric form keeps
        // TIR -> 1 so transmissive glass reflects past the critical angle instead of going dark.
        // A transmitted direction takes the half vector of its mirror image above the surface.
        const float widoth = abs(dot(wi, normalize(wi + float3(wo.xy, abs(wo.z)))));
        const float f = fresnel_dielectric(widoth, eta);
        ShadingFunctionEval e = ShadingFunctionEval::mix(lerp(base_e.f, layer_e.f, f), base_e,
                                                         layer_e, fresnel_dielectric(wi.z, eta));

        // No film: plain Fresnel mix; also folds the thin-film term away when iridescence is
        // constant 0.
        if (iridescence <= 0.0f) {
            return e;
        }

        // Per-channel energy split: the reflected fraction is irf, the diffuse base carries the
        // complementary 1 - irf (Belcour); the transmitted thin-film colour is the complement.
        const float3 irf = fresnel_iridescent(1.0f, film_ior, float3(ior_f0), thickness, widoth);
        const float3 iridescent = (1.0f - irf) * base_e.f + irf * layer_e.f;

        e.f = lerp(e.f, iridescent, iridescence);
        return e;
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return none;
        }
        // Macro-normal Fresnel as the lobe-selection probability (no half vector exists yet);
        // pdf() mirrors it, the sample weight corrects the difference to eval.
        const float f = fresnel_dielectric(wi.z, eta);
        if (rng.next_float() < f) {
            return layer.sample(wi, rng);
        }
        return base.sample(wi, rng);
    }

    float pdf(const float3 wi, const float3 wo) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return 0.0f;
        }
        const float f = fresnel_dielectric(wi.z, eta);
        return lerp(base.pdf(wi, wo), layer.pdf(wi, wo), f);
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return none;
        }
        // Sample layer or base by Fresnel, evaluate the combined pdf/weight, propagate the
        // chosen sub-BSDF's lobe.
        const float f = fresnel_dielectric(wi.z, eta);
        const bool take_layer = rng.next_float() < f;
        Optional<ShadingFunctionSample> sub =
            take_layer ? layer.sample_eval(wi, rng) : base.sample_eval(wi, rng);
        if (let s = sub) {
            // The Fresnel cancels against the probability of having picked that lobe.
            if (bsdf_lobe_is_delta(s.lobe)) {
                return ShadingFunctionSample(s.wo, (take_layer ? f : 1.0f - f) * s.pdf, s.weight,
                                             s.lobe, s.alpha);
            }
            const ShadingFunctionEval e = eval_pdf(wi, s.wo, rng);
            return ShadingFunctionSample(s.wo, e.pdf, e.f / e.pdf, s.lobe, e.alpha);
        }
        return none;
    }

    Albedo get_albedo(const float3 wi) {
        float3 spec = layer.get_preintegrated_specular(float3(ior_f0), wi);
        if (iridescence > 0.0f) {
            // Modulate the specular fraction by the thin-film hue at the view angle.
            const float3 irf = fresnel_iridescent(1.0f, film_ior, float3(ior_f0), thickness, wi.z);
            const float die = fresnel_dielectric(wi.z, eta);
            spec = clamp(spec * lerp(float3(1.0f), irf / max(die, 1e-4f), iridescence), 0.0f, 1.0f);
        }
        const Albedo transmitted = base.get_albedo(wi).scaled(1.0f - spec);
        return Albedo(transmitted.diffuse, transmitted.specular + spec);
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return layer.get_preintegrated_specular(F0, wi);
    }

    // Weighted RMS, by the share of the response the layer takes at normal incidence.
    property float effective_alpha {
        get {
            return sqrt(lerp(pow2(base.effective_alpha), pow2(layer.effective_alpha), ior_f0));
        }
    }

    property float specular_alpha {
        get {
            return layer.specular_alpha;
        }
    }

    uint get_lobe_types() {
        return layer.get_lobe_types() | base.get_lobe_types();
    }
}

// Coupled rough dielectric (GGX glass) whose interface reflectance is the Belcour-Barla thin-film
// reflectance (RGB, at the microfacet angle). The microfacet is sampled first, so a facet in total
// internal reflection reflects instead of terminating the path. Energy conserves per channel:
// reflection carries R, transmission carries 1 - R. eta = incident / transmitted index.
struct IridescentRoughDielectricBSDF : BSDF {
    float alpha;
    float eta;
    float3 tint; // transmission colour
    float3 base_f0;
    float film_ior;
    float thickness;
    float iridescence;
    bool thin; // a thin wall: the transmission is the reflection mirrored through the surface

    __init(const float alpha,
           const float eta,
           const float3 tint,
           const float3 base_f0,
           const float film_ior,
           const float thickness,
           const float iridescence,
           const bool thin = false) {
        this.alpha = alpha;
        this.eta = eta;
        this.tint = tint;
        this.base_f0 = base_f0;
        this.film_ior = film_ior;
        this.thickness = thickness;
        this.iridescence = iridescence;
        this.thin = thin;
    }

    // Interface reflectance at the microfacet angle: plain dielectric Fresnel blended towards the
    // thin-film reflectance by `iridescence`.
    float3 reflectance(const float widoth) {
        const float dielectric = fresnel_dielectric(widoth, eta);
        if (iridescence <= 0.0f) {
            return float3(dielectric);
        }
        return lerp(float3(dielectric),
                    fresnel_iridescent(1.0f, film_ior, base_f0, thickness, widoth), iridescence);
    }

    // Both leave the refraction Jacobian singular: no microfacet bends the ray at eta 1.
    bool is_delta() {
        return (eta == 1.0f && !thin) || alpha < BSDF_SMOOTH_ALPHA;
    }

    Optional<float3> sample(const float3 wi, inout RandomGenerator rng) {
        if (let s = sample_eval(wi, rng)) {
            return s.wo;
        }
        return none;
    }

    float pdf(const float3 wi, const float3 wo) {
        if (is_delta() || wi.z < BSDF_MIN_COS_THETA) {
            return 0.0f;
        }
        const float alpha_squared = pow2(alpha);
        if (abs(wo.z) > BSDF_MIN_COS_THETA && (thin || wo.z > 0.0f)) {
            const float3 h = normalize(wi + float3(wo.xy, abs(wo.z)));
            const float p = max3(reflectance(abs(dot(wi, h))));
            return select(wo.z > 0.0f, p, 1.0f - p) * ggx_VNDF_pdf_wo(wi.z, h, alpha_squared);
        }
        if (wo.z < -BSDF_MIN_COS_THETA) {
            float3 h = normalize(wo + wi * eta);
            h *= sign(h.z);
            const float p = max3(reflectance(abs(dot(wi, h))));
            const float wodoth = dot(wo, h);
            const float denom = wodoth + eta * dot(wi, h);
            return (1.0f - p) * ggx_VNDF_H_pdf(wi, h, alpha_squared) * abs(wodoth) / pow2(denom);
        }
        return 0.0f;
    }

    ShadingFunctionEval eval_pdf(const float3 wi, const float3 wo, inout RandomGenerator rng) {
        if (is_delta() || wi.z < BSDF_MIN_COS_THETA) {
            return ShadingFunctionEval(float3(0.0f), 0.0f);
        }
        if (abs(wo.z) > BSDF_MIN_COS_THETA && (thin || wo.z > 0.0f)) {
            const float3 wo_up = float3(wo.xy, abs(wo.z));
            const float3 R = reflectance(abs(dot(wi, normalize(wi + wo_up))));
            ShadingFunctionEval e = GGXBRDF(alpha).eval_pdf(wi, wo_up, rng);
            e.f *= select(wo.z > 0.0f, R, (1.0f - R) * tint);
            e.pdf *= select(wo.z > 0.0f, max3(R), 1.0f - max3(R));
            return e;
        }
        if (wo.z < -BSDF_MIN_COS_THETA) {
            float3 h = normalize(wo + wi * eta);
            h *= sign(h.z);
            const float3 R = reflectance(abs(dot(wi, h)));
            ShadingFunctionEval e = GGXBTDF(alpha, eta, tint).eval_pdf(wi, wo, rng);
            e.f *= 1.0f - R;
            e.pdf *= 1.0f - max3(R);
            return e;
        }
        return ShadingFunctionEval(float3(0.0f), 0.0f);
    }

    override Optional<ShadingFunctionSample> sample_eval(const float3 wi,
                                                         inout RandomGenerator rng) {
        if (wi.z < BSDF_MIN_COS_THETA) {
            return none;
        }
        if (is_delta()) {
            // the film still reflects where the indices match
            const float3 R_delta = reflectance(wi.z);
            const float p_delta = max3(R_delta);
            if (rng.next_float() < p_delta) {
                return ShadingFunctionSample(reflect_z(wi), p_delta, R_delta / p_delta,
                                             BSDFLobe::DeltaReflection);
            }
            if (thin) {
                return ShadingFunctionSample(-wi, 1.0f - p_delta,
                                             (1.0f - R_delta) / (1.0f - p_delta) * tint,
                                             BSDFLobe::DeltaTransmission);
            }
            const float3 wt = refract(-wi, float3(0.0f, 0.0f, 1.0f), eta);
            if (all(wt == float3(0.0f))) {
                return ShadingFunctionSample(reflect_z(wi), 1.0f, float3(1.0f),
                                             BSDFLobe::DeltaReflection);
            }
            return ShadingFunctionSample(wt, 1.0f - p_delta,
                                         ((1.0f - R_delta) / (1.0f - p_delta)) * pow2(eta) * tint,
                                         BSDFLobe::DeltaTransmission);
        }
        const float alpha_squared = pow2(alpha);
        const float3 wm = ggx_VNDF_sample_H(wi, alpha, rng.next_float2());
        const float widoth = dot(wi, wm);
        const float3 R = reflectance(abs(widoth));
        const float p = max3(R); // scalar selection probability; full TIR -> 1 -> always reflect

        const bool reflected = rng.next_float() < p;
        if (reflected || thin) {
            // Reflection, for a thin wall also its mirror image. Weight = (R / p) resp.
            // ((1 - R) / (1 - p)) tint times the bare VNDF weight G2 / G1.
            const float3 wo = reflect2(wi, wm, widoth);
            if (wo.z < BSDF_MIN_COS_THETA) {
                return none;
            }
            const float g = smith_g2_over_widotn(wo.z, wi.z, alpha_squared) /
                            smith_g1_over_widotn(wi.z, alpha_squared);
            const float pdf = ggx_VNDF_pdf_wo(wi.z, wm, alpha_squared);
            if (reflected) {
                return ShadingFunctionSample(wo, p * pdf, (R / p) * g, BSDFLobe::GlossyReflection,
                                             alpha);
            }
            return ShadingFunctionSample(float3(wo.xy, -wo.z), (1.0f - p) * pdf,
                                         ((1.0f - R) / (1.0f - p)) * tint * g,
                                         BSDFLobe::GlossyTransmission, alpha);
        }

        // Refraction. Real TIR was already routed to reflection (p == 1); a refraction failure here
        // is a numerical edge near the critical angle and contributes negligibly.
        const float3 wo = refract(-wi, wm, eta);
        if (all(wo == float3(0.0f)) || wo.z > -BSDF_MIN_COS_THETA) {
            return none;
        }
        const float wodoth = dot(wo, wm);
        const float denom = wodoth + eta * widoth;
        const float pdf =
            (1.0f - p) * ggx_VNDF_H_pdf(wi, wm, alpha_squared) * abs(wodoth) / pow2(denom);
        // Weight = ((1 - R) / (1 - p)) per channel times the eta^2 radiance factor and tint.
        const float g = smith_g2_over_widotn(abs(wo.z), wi.z, alpha_squared) /
                        smith_g1_over_widotn(wi.z, alpha_squared);
        return ShadingFunctionSample(wo, pdf, ((1.0f - R) / (1.0f - p)) * pow2(eta) * tint * g,
                                     BSDFLobe::GlossyTransmission, alpha);
    }

    Albedo get_albedo(const float3 wi) {
        // The thin-film hue (at the view angle) modulates the reflected fraction.
        const float3 f0 = float3(pow2((1.0f - eta) / (1.0f + eta)));
        float3 spec = GGXBRDF(alpha).get_preintegrated_specular(f0, wi);
        if (iridescence > 0.0f) {
            spec = clamp(spec * reflectance(wi.z) / max(fresnel_dielectric(wi.z, eta), 1e-4f), 0.0f,
                         1.0f);
        }
        // a thin wall transmits through the mirrored reflection lobe, with its single-scattering
        // loss
        const float3 transmitted =
            thin ? max(GGXBRDF(alpha).get_preintegrated_specular(float3(1.0f), wi) - spec, 0.0f)
                 : 1.0f - spec;
        return Albedo::specular_only(spec + transmitted * tint);
    }

    float3 get_preintegrated_specular(const float3 F0, const float3 wi) {
        return GGXBRDF(alpha).get_preintegrated_specular(F0, wi);
    }

    property float effective_alpha {
        get {
            return alpha;
        }
    }

    property float specular_alpha {
        get {
            return alpha;
        }
    }

    uint get_lobe_types() {
        if (is_delta()) {
            return uint(BSDFLobe::DeltaReflection) | uint(BSDFLobe::DeltaTransmission);
        }
        return uint(BSDFLobe::GlossyReflection) | uint(BSDFLobe::GlossyTransmission);
    }
}

} // namespace merian
