#include "merian-graph/nodes/oidn/exposure.slangh"

import merian_shaders.colors.colorspaces;

using merian;

[vk::constant_id(0)]
const uint workgroup_size_x = 8;
[vk::constant_id(1)]
const uint workgroup_size_y = 8;

static const uint BIN_SIZE = 16;
static const float MIN_LUMINANCE = 1e-8;

Sampler2D<float4> in_src;
// the sum of the log luminances and the number of bins
RWStructuredBuffer<int> out_luminance;

// https://github.com/RenderKit/oidn/blob/master/devices/gpu/gpu_autoexposure.h
[numthreads(workgroup_size_x, workgroup_size_y, 1)]
[shader("compute")]
void main(const uint2 bin: SV_DispatchThreadID) {
    uint2 extent;
    in_src.GetDimensions(extent.x, extent.y);
    const uint2 bin_count = (extent + BIN_SIZE - 1) / BIN_SIZE;
    if (any(bin >= bin_count))
        return;

    const uint2 begin = bin * extent / bin_count;
    const uint2 end = (bin + 1) * extent / bin_count;
    float sum = 0;
    for (uint y = begin.y; y < end.y; y++) {
        for (uint x = begin.x; x < end.x; x++) {
            const float luminance = yuv_luminance(in_src[uint2(x, y)].rgb);
            if (luminance > 0 && !isinf(luminance))
                sum += luminance;
        }
    }

    const uint2 size = end - begin;
    const float average = sum / (size.x * size.y);
    if (average > MIN_LUMINANCE && !isinf(average)) {
        InterlockedAdd(out_luminance[0], int(round(log2(average) * LOG_LUMINANCE_SCALE)));
        InterlockedAdd(out_luminance[1], 1);
    }
}
