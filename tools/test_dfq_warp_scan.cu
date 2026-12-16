#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "dfq_warp_scan.cuh"
#include "dfq_balanced_scan.cuh"

static void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::fprintf(stderr, "%s: %s\n", operation, cudaGetErrorString(error));
        std::exit(1);
    }
}

__global__ void count_indices(int* hits, int* cta_counts, int vertices) {
    for (size_t base = 0; base < (size_t)vertices; base += (size_t)blockDim.x * gridDim.x) {
        size_t idx = dfq_warp_scan_index(base);
        if (idx < (size_t)vertices) {
            atomicAdd(&hits[idx], 1);
            atomicAdd(&cta_counts[blockIdx.x], 1);
        }
    }
}

__global__ void count_balanced_indices(int* hits, int* cta_counts, int* out_of_bounds, int vertices) {
    size_t begin, end;
    dfq_balanced_scan_bounds(vertices, begin, end);
    for (size_t base = begin; base < end; base += blockDim.x) {
        size_t idx = base + threadIdx.x;
        if (idx < end) {
            if (idx >= (size_t)vertices) atomicExch(out_of_bounds, 1);
            else {
                atomicAdd(&hits[idx], 1);
                atomicAdd(&cta_counts[blockIdx.x], 1);
            }
        }
    }
}

int main() {
    constexpr int blocks = 82, threads = 1024, max_vertices = 167937;
    int *hits, *cta_counts, *out_of_bounds;
    check(cudaMallocManaged(&hits, sizeof(int) * max_vertices), "allocate hits");
    check(cudaMallocManaged(&cta_counts, sizeof(int) * blocks), "allocate CTA counts");
    check(cudaMallocManaged(&out_of_bounds, sizeof(int)), "allocate bounds status");
    for (int vertices : std::vector<int>{1, 31, 32, 33, 2623, 2624, 2625, 13999, 14000,
                                         83967, 83968, 83969, max_vertices}) {
        check(cudaMemset(hits, 0, sizeof(int) * vertices), "clear hits");
        check(cudaMemset(cta_counts, 0, sizeof(int) * blocks), "clear CTA counts");
        count_indices<<<blocks, threads>>>(hits, cta_counts, vertices);
        check(cudaGetLastError(), "launch index test");
        check(cudaDeviceSynchronize(), "execute index test");
        for (int i = 0; i < vertices; ++i) {
            if (hits[i] != 1) {
                std::fprintf(stderr, "vertices=%d index=%d hits=%d\n", vertices, i, hits[i]);
                return 1;
            }
        }
        if (vertices == 14000) {
            for (int i = 0; i < blocks; ++i) {
                if (cta_counts[i] < 160 || cta_counts[i] > 192) {
                    std::fprintf(stderr, "CTA %d received %d nodes\n", i, cta_counts[i]);
                    return 1;
                }
            }
        }
    }
    for (int vertices : std::vector<int>{1, 31, 32, 33, 81, 82, 83, 1024, 2623, 2624,
                                         13999, 14000, 83967, 83968, 83969, max_vertices}) {
        check(cudaMemset(hits, 0, sizeof(int) * vertices), "clear balanced hits");
        check(cudaMemset(cta_counts, 0, sizeof(int) * blocks), "clear balanced CTA counts");
        check(cudaMemset(out_of_bounds, 0, sizeof(int)), "clear bounds status");
        count_balanced_indices<<<blocks, threads>>>(hits, cta_counts, out_of_bounds, vertices);
        check(cudaGetLastError(), "launch balanced index test");
        check(cudaDeviceSynchronize(), "execute balanced index test");
        if (*out_of_bounds) {
            std::fprintf(stderr, "vertices=%d out of bounds\n", vertices);
            return 1;
        }
        for (int i = 0; i < vertices; ++i) {
            if (hits[i] != 1) {
                std::fprintf(stderr, "balanced vertices=%d index=%d hits=%d\n", vertices, i, hits[i]);
                return 1;
            }
        }
        int low = vertices / blocks, high = (vertices + blocks - 1) / blocks;
        for (int i = 0; i < blocks; ++i) {
            if (cta_counts[i] < low || cta_counts[i] > high) {
                std::fprintf(stderr, "balanced vertices=%d CTA=%d count=%d\n", vertices, i, cta_counts[i]);
                return 1;
            }
        }
    }
    check(cudaFree(hits), "free hits");
    check(cudaFree(cta_counts), "free CTA counts");
    check(cudaFree(out_of_bounds), "free bounds status");
    std::puts("warp scan index test passed");
    std::puts("balanced scan index test passed");
}
