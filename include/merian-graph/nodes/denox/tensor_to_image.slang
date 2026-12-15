#include "merian-graph/nodes/denox/tensor_layout.slangh"

StructuredBuffer<half> tensor;
RWTexture2D<float4> image;

[vk::push_constant]
ConstantBuffer<TensorLayout> layout;

[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 pixel: SV_DispatchThreadID) {
    if (pixel.x >= layout.width || pixel.y >= layout.height)
        return;

    float4 texel = float4(0, 0, 0, 1);
    const uint index = layout.index(pixel);
    for (uint channel = 0; channel < layout.channels; channel++)
        texel[channel] = tensor[index + channel];
    image.Store(pixel, texel);
}
