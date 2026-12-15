#include "merian-graph/nodes/oidn/oidn_image.slangh"

import merian_shaders.gbuffer;

using merian;

ParameterBlock<GBuffer> in_gbuffer;
Sampler2D<float4> in_src;
RWStructuredBuffer<half> out_tensor;

static const float FLOAT_MAX = 3.402823466e+38;

[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 pixel: SV_DispatchThreadID) {
    if (pixel.x >= layout.width || pixel.y >= layout.height)
        return;

    const float3 color =
        clamp(nan_to_zero(in_src[pixel].rgb * get_exposure()), 0.0, FLOAT_MAX);
    const float3 albedo = saturate(nan_to_zero(in_gbuffer.get_albedo(pixel)));
    const float3 normal = clamp(nan_to_zero(in_gbuffer.get_normal(pixel)), -1.0, 1.0) * 0.5 + 0.5;

    const uint index = layout.index(pixel);
    for (uint channel = 0; channel < 3; channel++) {
        out_tensor[index + channel] = half(PU::forward(color[channel]));
        out_tensor[index + 3 + channel] = half(albedo[channel]);
        out_tensor[index + 6 + channel] = half(normal[channel]);
    }
}
