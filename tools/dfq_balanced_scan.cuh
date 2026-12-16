#pragma once

__device__ __forceinline__ void dfq_balanced_scan_bounds(
    size_t vertices, size_t& begin, size_t& end) {
    begin = vertices * blockIdx.x / gridDim.x;
    end = vertices * (blockIdx.x + 1) / gridDim.x;
}
