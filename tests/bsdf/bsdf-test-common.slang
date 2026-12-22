// Shared by the generic BSDF check shader and the per-type link-time config
// modules. Each config module reads the fields relevant to its BSDF.

namespace merian_test {

struct BSDFParams {
    float3 albedo;
    float alpha;
    float3 f0;
    float ior_f0;
    float alpha_bitangent; // second GGX axis for anisotropic configs
    float iridescence;     // thin-film strength for iridescent configs
    float mix_weight;      // lobe selection weight for mixed configs
    float eta;             // relative IOR (incident / transmitted) for dielectric configs
    uint thin;             // the transmission passes a thin wall: no eta^2 radiance compression
}

} // namespace merian_test
