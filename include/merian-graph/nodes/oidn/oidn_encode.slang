#include "merian-graph/nodes/oidn/oidn_image.slangh"

import merian_shaders.gbuffer;

using merian;

ParameterBlock<GBuffer> in_gbuffer;
Sampler2D<float4> in_src;
Sampler2D<float4> in_prev_color;
Sampler2D<uint4> in_prev_features;
RWStructuredBuffer<half> out_tensor;
RWTexture2D<float4> out_color;
RWTexture2D<uint4> out_features;

struct PushConstant {
    TensorLayout layout;
    float frame_weight;
};

[vk::push_constant]
ConstantBuffer<PushConstant> pc;

static const float FLOAT_MAX = 3.402823466e+38;

struct Sample {
    float3 color;
    float3 albedo;
    float3 normal;

    static Sample load(const uint2 pixel) {
        const float3 color = in_src[pixel].rgb;
        return {any(isnan(color) || isinf(color)) ? float3(0) : color,
                saturate(nan_to_zero(in_gbuffer.get_albedo(pixel))),
                clamp(nan_to_zero(in_gbuffer.get_normal(pixel)), -1.0, 1.0) * 0.5 + 0.5};
    }

    static Sample load_prev(const uint2 pixel) {
        const uint4 features = in_prev_features[pixel];
        const float2 albedo_rg = unpackUnorm2x16ToFloat(features.x);
        const float2 albedo_b_normal_x = unpackUnorm2x16ToFloat(features.y);
        return {in_prev_color[pixel].rgb, float3(albedo_rg, albedo_b_normal_x.x),
                float3(albedo_b_normal_x.y, unpackUnorm2x16ToFloat(features.z))};
    }

    void store(const uint2 pixel) {
        out_color.Store(pixel, float4(color, 1));
        out_features.Store(pixel, uint4(packUnorm2x16(albedo.rg),
                                        packUnorm2x16(float2(albedo.b, normal.x)),
                                        packUnorm2x16(normal.yz), 0));
    }
};

[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 pixel: SV_DispatchThreadID) {
    if (pixel.x >= pc.layout.width || pixel.y >= pc.layout.height)
        return;

    Sample mean = Sample.load(pixel);
    if (pc.frame_weight < 1) {
        const Sample prev = Sample.load_prev(pixel);
        mean.color = lerp(prev.color, mean.color, pc.frame_weight);
        mean.albedo = lerp(prev.albedo, mean.albedo, pc.frame_weight);
        mean.normal = lerp(prev.normal, mean.normal, pc.frame_weight);
    }
    mean.store(pixel);

    const float3 color = clamp(mean.color * get_exposure(), 0.0, FLOAT_MAX);
    const uint index = pc.layout.index(pixel);
    for (uint channel = 0; channel < 3; channel++) {
        out_tensor[index + channel] = half(PU::forward(color[channel]));
        out_tensor[index + 3 + channel] = half(mean.albedo[channel]);
        out_tensor[index + 6 + channel] = half(mean.normal[channel]);
    }
}
