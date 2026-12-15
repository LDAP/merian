#include "merian-graph/nodes/denox/tensor_layout.slangh"

Sampler2D<float4> image;
RWStructuredBuffer<half> tensor;

[vk::push_constant]
ConstantBuffer<TensorLayout> layout;

[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 pixel: SV_DispatchThreadID) {
    if (pixel.x >= layout.width || pixel.y >= layout.height)
        return;

    const half4 texel = half4(image[pixel]);
    const uint index = layout.index(pixel);
    for (uint channel = 0; channel < layout.channels; channel++)
        tensor[index + channel] = texel[channel];
}
