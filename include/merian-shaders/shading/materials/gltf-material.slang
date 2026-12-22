
import merian_shaders.shading.materials.material;
import merian_shaders.shading.bsdfs.brdf_ggx;
import merian_shaders.shading.bsdfs.brdf_sheen;
import merian_shaders.shading.bsdfs.bsdf_conductor_fresnel;
import merian_shaders.shading.bsdfs.bsdf_diffuse_transmission;
import merian_shaders.shading.bsdfs.bsdf_fresnel_mix;
import merian_shaders.shading.bsdfs.bsdf_iridescence;
import merian_shaders.shading.bsdfs.bsdf_mix;
import merian_shaders.shading.bsdfs.bsdf_sheen_layer;
import merian_shaders.utils.normal_map;

namespace merian {

// https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#complete-model

typealias GltfDiffuseDielectric = IridescentFresnelMixBSDF<SpecularBRDF, DiffuseTransmissionBSDF>;
// KHR_materials_transmission: coupled iridescent rough dielectric, mixed by the weight. Without
// KHR_materials_volume it is thin-walled: the specular_btdf is the specular lobe mirrored through
// the surface.
typealias GltfDielectric = MixBSDF<GltfDiffuseDielectric, IridescentRoughDielectricBSDF>;
typealias GltfConductor = IridescentConductorBSDF<SpecularBRDF>;
typealias GltfReflective = MixBSDF<GltfDielectric, GltfConductor>;
// KHR_materials_sheen: sheen lobe over the reflective base.
typealias GltfSheened = SheenLayerBSDF<GltfReflective>;
// KHR_materials_clearcoat: a GGX coat over the sheened surface, by the clearcoat weight.
typealias GltfBSDF = FresnelMixBSDF<SpecularBRDF, GltfSheened>;

static const float GLTF_DIELECTRIC_IOR_F0 = 0.04f; // equals ior = 1.5

// Optional extension payloads, each gated by a bool generic on GltfMaterial.
struct GltfTransmission {
    float weight;
};
struct GltfVolume {
    float3 absorption; // precomputed sigma_a (Beer-Lambert)
};
struct GltfDiffuseTransmission {
    float factor;
    float3 color;
    TextureID texture;
    TextureID color_texture;
};
struct GltfClearcoat {
    float weight;
    float roughness;
    TextureID texture;
    TextureID roughness_texture;
};
struct GltfSheen {
    float3 color;
    float roughness;
    TextureID color_texture;
    TextureID roughness_texture;
};
struct GltfIridescence {
    float factor;
    float ior;
    float thickness_min; // nm
    float thickness_max; // nm
    TextureID texture;
    TextureID thickness_texture;
};
struct GltfAnisotropy {
    float strength;
    float rotation; // radians, counter-clockwise from the tangent
    TextureID texture;
};

struct GltfMaterial<let TRANSMISSION : bool = false,
                    let VOLUME : bool = false,
                    let DIFFUSE_TRANSMISSION : bool = false,
                    let CLEARCOAT : bool = false,
                    let SHEEN : bool = false,
                    let IRIDESCENCE : bool = false,
                    let ANISOTROPY : bool = false> : MaterialModel {
    typealias MaterialSampleImpl = GltfMaterialSample;

    MaterialHeader header; // alpha_texture_id = baseColor texture
    float4 base_color_factor;
    float3 emissive_factor;
    float metallic_factor;
    float roughness_factor;
    float normal_scale;
    float occlusion_strength;
    float ior;
    TextureID metallic_roughness_texture;
    TextureID normal_texture;
    TextureID occlusion_texture;
    TextureID emissive_texture;

    Conditional<GltfTransmission, TRANSMISSION> transmission;
    Conditional<GltfVolume, VOLUME> volume;
    Conditional<GltfDiffuseTransmission, DIFFUSE_TRANSMISSION> diffuse_transmission;
    Conditional<GltfClearcoat, CLEARCOAT> clearcoat;
    Conditional<GltfSheen, SHEEN> sheen;
    Conditional<GltfIridescence, IRIDESCENCE> iridescence;
    Conditional<GltfAnisotropy, ANISOTROPY> anisotropy;

    property Optional<GltfTransmission> transmission_opt {
        get {
            return transmission;
        }
    }
    property Optional<GltfVolume> volume_opt {
        get {
            return volume;
        }
    }
    property Optional<GltfDiffuseTransmission> diffuse_transmission_opt {
        get {
            return diffuse_transmission;
        }
    }
    property Optional<GltfClearcoat> clearcoat_opt {
        get {
            return clearcoat;
        }
    }
    property Optional<GltfSheen> sheen_opt {
        get {
            return sheen;
        }
    }
    property Optional<GltfIridescence> iridescence_opt {
        get {
            return iridescence;
        }
    }
    property Optional<GltfAnisotropy> anisotropy_opt {
        get {
            return anisotropy;
        }
    }

    override float3 get_emission(const ShadingData sd,
                                 const Textures textures,
                                 const LODSampler2D lod) {
        float3 emission = emissive_factor;
        if (emissive_texture != TextureID(-1)) {
            emission *= textures.sample(lod, emissive_texture, sd.uv).rgb;
        }
        return emission;
    }

    GltfMaterialSample get_sample(const ShadingData sd,
                                  const Textures textures,
                                  const LODSampler2D lod,
                                  out float3 out_emission,
                                  out OrthonormalFrame out_shading_frame) {
        const LOD0Sampler lod0;

        float4 base = base_color_factor;
        if (let tex = header.get_alpha_texture_id()) {
            base *= textures.sample(lod, tex, sd.uv);
        }

        float metallic = metallic_factor;
        float roughness = roughness_factor;
        if (metallic_roughness_texture != TextureID(-1)) {
            const float4 mr = textures.sample(lod0, metallic_roughness_texture, sd.uv);
            roughness *= mr.g;
            metallic *= mr.b;
        }

        // normal map per glTF: xy = (2*sample - 1) * normal_scale; z reconstructed
        OrthonormalFrame shading_frame = sd.frame;
        if (normal_texture != TextureID(-1)) {
            const float3 raw = textures.sample(lod0, normal_texture, sd.uv).rgb;
            const float2 nxy = (raw.xy * 2.0f - 1.0f) * normal_scale;
            const float nz = sqrt(max(0.0f, 1.0f - dot(nxy, nxy)));
            const OrthonormalFrame mapped = sd.frame.apply_normal_map(float3(nxy, nz));
            if (merian_hint_clamp_normals) {
                const float3 clamped_n =
                    keller_clamp_normal(mapped.get_normal(), sd.face_normal, sd.wi);
                shading_frame =
                    OrthonormalFrame(clamped_n, mapped.get_tangent(), mapped.get_handedness());
            } else {
                shading_frame = mapped;
            }
        }

        float3 emission = emissive_factor;
        if (emissive_texture != TextureID(-1)) {
            emission *= textures.sample(lod, emissive_texture, sd.uv).rgb;
        }

        const float alpha = ggx_roughness_to_alpha(roughness);

        // KHR_materials_anisotropy
        float2 specular_alpha = float2(alpha);
        if (let aniso = anisotropy_opt) {
            float strength = aniso.strength;
            float2 dir = float2(cos(aniso.rotation), sin(aniso.rotation));
            if (aniso.texture != TextureID(-1)) {
                const float3 a = textures.sample(lod0, aniso.texture, sd.uv).rgb;
                const float2 d = normalize(a.xy * 2.0f - 1.0f);
                dir = float2(dir.x * d.x - dir.y * d.y, dir.x * d.y + dir.y * d.x);
                strength *= a.b;
            }
            if (strength > 0.0f) {
                specular_alpha.x = lerp(alpha, 1.0f, strength * strength);
                const float3 t =
                    dir.x * shading_frame.get_tangent() + dir.y * shading_frame.get_bitangent();
                shading_frame = OrthonormalFrame(shading_frame.get_normal(), t);
            }
        }

        // dielectric specular F0 from the IOR (KHR_materials_ior; default 1.5 -> 0.04).
        const float ior_r = (ior - 1.0f) / (ior + 1.0f);
        const float dielectric_f0 = ior_r * ior_r;

        // Relative IOR (incident / transmitted); drives the Fresnel split and the refraction. A
        // thin wall faces air on both sides; a volume boundary is traced two-sided, so the face
        // alone says which side of the interface the ray is on.
        const float eta = select(sd.front_facing || !VOLUME, 1.0f / ior, ior);
        float tw = 0.0f;
        if (let trans = transmission_opt) {
            tw = trans.weight;
        }

        float diffuse_transmission_weight = 0.0f;
        float3 diffuse_transmission_color = float3(1.0f);
        if (let diffuse_trans = diffuse_transmission_opt) {
            diffuse_transmission_weight = diffuse_trans.factor;
            if (diffuse_trans.texture != TextureID(-1)) {
                diffuse_transmission_weight *=
                    textures.sample(lod0, diffuse_trans.texture, sd.uv).a;
            }
            diffuse_transmission_color = diffuse_trans.color;
            if (diffuse_trans.color_texture != TextureID(-1)) {
                diffuse_transmission_color *=
                    textures.sample(lod, diffuse_trans.color_texture, sd.uv).rgb;
            }
        }

        float iridescence_factor = 0.0f;
        float iri_ior = 1.0f;
        float iri_thickness = 0.0f;
        if (let iri = iridescence_opt) {
            iridescence_factor = iri.factor;
            if (iri.texture != TextureID(-1)) {
                iridescence_factor *= textures.sample(lod0, iri.texture, sd.uv).r;
            }
            iri_ior = iri.ior;
            // Thickness texture green channel selects between min and max; absent -> max.
            float t = 1.0f;
            if (iri.thickness_texture != TextureID(-1)) {
                t = textures.sample(lod0, iri.thickness_texture, sd.uv).g;
            }
            iri_thickness = lerp(iri.thickness_min, iri.thickness_max, t);
        }

        float coat_weight = 0.0f;
        float coat_alpha = 0.0f;
        if (let coat = clearcoat_opt) {
            coat_weight = coat.weight;
            if (coat.texture != TextureID(-1)) {
                coat_weight *= textures.sample(lod0, coat.texture, sd.uv).r;
            }
            float coat_rough = coat.roughness;
            if (coat.roughness_texture != TextureID(-1)) {
                coat_rough *= textures.sample(lod0, coat.roughness_texture, sd.uv).g;
            }
            coat_alpha = ggx_roughness_to_alpha(coat_rough);
        }

        // volume absorption, entered on a front-face transmission.
        float3 absorb = float3(0.0f);
        if (sd.front_facing) {
            if (let vol = volume_opt) {
                absorb = vol.absorption;
            }
        }

        // Sheen colour and roughness (colour 0 -> the sheen lobe drops out).
        float3 sheen_col = float3(0.0f);
        float sheen_rough = 0.0f;
        if (let sh = sheen_opt) {
            sheen_col = sh.color;
            if (sh.color_texture != TextureID(-1)) {
                sheen_col *= textures.sample(lod, sh.color_texture, sd.uv).rgb;
            }
            sheen_rough = sh.roughness;
            if (sh.roughness_texture != TextureID(-1)) {
                sheen_rough *= textures.sample(lod0, sh.roughness_texture, sd.uv).a;
            }
        }
        GltfMaterialSample s;
        s.base_color = base.rgb;
        s.metalness = metallic;
        s.alpha = alpha;
        s.tangent_alpha = specular_alpha.x;
        s.dielectric_f0 = dielectric_f0;
        s.eta = eta;
        s.volume = VOLUME;
        s.transmission_weight = tw;
        s.diffuse_transmission_weight = diffuse_transmission_weight;
        s.diffuse_transmission_color = diffuse_transmission_color;
        s.iridescence_factor = iridescence_factor;
        s.iridescence_ior = iri_ior;
        s.iridescence_thickness = iri_thickness;
        s.coat_weight = coat_weight;
        s.coat_alpha = coat_alpha;
        s.sheen_color = sheen_col;
        s.sheen_alpha = ggx_roughness_to_alpha(sheen_rough);
        s.absorption = absorb;
        out_shading_frame = shading_frame;
        out_emission = emission;
        return s;
    }
}

struct GltfMaterialSample : MaterialSample {
    typealias BSDFImpl = GltfBSDF;

    float3 base_color;
    float metalness;
    float alpha;
    float tangent_alpha;
    float dielectric_f0;
    float eta;
    bool volume; // the transmission refracts into a volume, else the surface is a thin wall
    float transmission_weight;
    float diffuse_transmission_weight;
    float3 diffuse_transmission_color;
    float iridescence_factor;
    float iridescence_ior;
    float iridescence_thickness;
    float coat_weight;
    float coat_alpha;
    float3 sheen_color;
    float sheen_alpha;
    float3 absorption;

    BSDFImpl get_bsdf() {
        const float2 specular_alpha = float2(tangent_alpha, alpha);
        const GltfDiffuseDielectric diffuse_dielectric = GltfDiffuseDielectric(
            SpecularBRDF(specular_alpha),
            DiffuseTransmissionBSDF(base_color * (1.0f - diffuse_transmission_weight),
                                    diffuse_transmission_color * diffuse_transmission_weight),
            dielectric_f0, eta, iridescence_ior, iridescence_thickness, iridescence_factor);
        const GltfDielectric dielectric =
            GltfDielectric(diffuse_dielectric,
                           IridescentRoughDielectricBSDF(
                               alpha, eta, base_color, float3(dielectric_f0), iridescence_ior,
                               iridescence_thickness, iridescence_factor, !volume),
                           transmission_weight);
        const GltfReflective reflective =
            GltfReflective(dielectric,
                           GltfConductor(SpecularBRDF(specular_alpha), base_color, iridescence_ior,
                                         iridescence_thickness, iridescence_factor),
                           metalness);
        const float max_sheen = max(sheen_color.r, max(sheen_color.g, sheen_color.b));
        const GltfSheened sheened =
            GltfSheened(SheenBRDF(sheen_color, sheen_alpha), reflective, sheen_alpha, max_sheen);
        return GltfBSDF(SpecularBRDF(coat_alpha), sheened, GLTF_DIELECTRIC_IOR_F0, coat_weight);
    }

    override IsotropicVolume get_interior_volume() {
        return IsotropicVolume(absorption, float3(0.0f), select(volume, eta, 1.0f));
    }
}

} // namespace merian
