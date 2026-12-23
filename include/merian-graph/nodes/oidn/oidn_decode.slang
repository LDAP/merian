#include "merian-graph/nodes/oidn/oidn_image.slangh"

StructuredBuffer<half> in_tensor;
RWTexture2D<float4> out_out;

[vk::push_constant]
ConstantBuffer<TensorLayout> layout;

[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 pixel: SV_DispatchThreadID) {
    if (pixel.x >= layout.width || pixel.y >= layout.height)
        return;

    const uint index = layout.index(pixel);
    float3 color;
    for (uint channel = 0; channel < 3; channel++) {
        const float value = in_tensor[index + channel];
        color[channel] = PU::inverse(value > 0 ? value : 0.0);
    }
    out_out.Store(pixel, float4(color / get_exposure(), 1));
}
