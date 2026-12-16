#pragma once

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>

inline void shuffle_cuda_check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        std::cerr << operation << ": " << cudaGetErrorString(error) << std::endl;
        std::exit(1);
    }
}

__global__ void shuffle_edges(const Node* old_nodes, const int* old_edges,
                              const Node* new_nodes, int* new_edges,
                              const int* permutation, int vertices) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;
    int stride = gridDim.x * blockDim.x / 32;
    for (int old = warp; old < vertices; old += stride) {
        Node src = old_nodes[old];
        int dest = new_nodes[permutation[old]].start;
        for (int j = lane; j < src.length; j += 32)
            new_edges[dest + j] = permutation[old_edges[src.start + j]];
    }
}

class ShuffledGraph {
    int vertices_;
    const Node* original_nodes_;
    const int* original_edges_;
    Node* nodes_ = nullptr;
    int* edges_ = nullptr;
    int* device_permutation_ = nullptr;
    std::vector<Node> original_host_, new_host_;
    std::vector<int> order_, permutation_;
    std::uint64_t fingerprint_ = 0;

public:
    ShuffledGraph(Node* nodes, int* edges, int vertices, int edge_count, int device)
        : vertices_(vertices), original_nodes_(nodes), original_edges_(edges),
          original_host_(nodes, nodes + vertices), new_host_(vertices),
          order_(vertices), permutation_(vertices) {
        shuffle_cuda_check(cudaMalloc(&nodes_, sizeof(Node) * vertices), "allocate shuffled nodes");
        shuffle_cuda_check(cudaMalloc(&edges_, sizeof(int) * (size_t)edge_count), "allocate shuffled edges");
        shuffle_cuda_check(cudaMalloc(&device_permutation_, sizeof(int) * vertices), "allocate permutation");
        cudaMemLocation location{};
        location.type = cudaMemLocationTypeDevice;
        location.id = device;
        shuffle_cuda_check(cudaMemPrefetchAsync(nodes, sizeof(Node) * vertices, location, 0, nullptr), "prefetch original nodes");
        shuffle_cuda_check(cudaMemPrefetchAsync(edges, sizeof(int) * (size_t)edge_count, location, 0, nullptr), "prefetch original edges");
    }

    void prepare(unsigned int seed) {
        std::iota(order_.begin(), order_.end(), 0);
        std::mt19937 rng(seed);
        std::shuffle(order_.begin(), order_.end(), rng);
        int offset = 0;
        fingerprint_ = 14695981039346656037ULL;
        for (int id = 0; id < vertices_; ++id) {
            int old = order_[id];
            permutation_[old] = id;
            fingerprint_ = (fingerprint_ ^ static_cast<std::uint32_t>(old)) * 1099511628211ULL;
            new_host_[id] = {offset, original_host_[old].length};
            offset += original_host_[old].length;
        }
        shuffle_cuda_check(cudaMemcpy(nodes_, new_host_.data(), sizeof(Node) * vertices_, cudaMemcpyHostToDevice), "copy shuffled nodes");
        shuffle_cuda_check(cudaMemcpy(device_permutation_, permutation_.data(), sizeof(int) * vertices_, cudaMemcpyHostToDevice), "copy permutation");
        shuffle_edges<<<256, 256>>>(original_nodes_, original_edges_, nodes_, edges_, device_permutation_, vertices_);
        shuffle_cuda_check(cudaGetLastError(), "launch edge shuffle");
        shuffle_cuda_check(cudaDeviceSynchronize(), "shuffle edges");
    }

    Node* nodes() const { return nodes_; }
    int* edges() const { return edges_; }
    int mapped(int old) const { return permutation_[old]; }
    std::uint64_t fingerprint() const { return fingerprint_; }

    ~ShuffledGraph() {
        shuffle_cuda_check(cudaFree(nodes_), "free shuffled nodes");
        shuffle_cuda_check(cudaFree(edges_), "free shuffled edges");
        shuffle_cuda_check(cudaFree(device_permutation_), "free permutation");
    }
};
