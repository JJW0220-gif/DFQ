#pragma once

__device__ __forceinline__ size_t dfq_warp_scan_index(size_t base) {
    size_t warp = threadIdx.x / 32;
    size_t lane = threadIdx.x % 32;
    return base + (warp * gridDim.x + blockIdx.x) * 32 + lane;
}
