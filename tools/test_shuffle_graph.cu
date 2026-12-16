#include <cuda_runtime.h>
#include <cassert>
#include <set>
#include <vector>

struct Node { int start; int length; };
#include "shuffle_graph.cuh"

int main() {
    const std::vector<Node> host_nodes{{0, 3}, {3, 0}, {3, 2}, {5, 1}, {6, 0}};
    const std::vector<int> host_edges{1, 1, 0, 4, 3, 2};
    Node* nodes;
    int* edges;
    shuffle_cuda_check(cudaMallocManaged(&nodes, sizeof(Node) * host_nodes.size()), "allocate nodes");
    shuffle_cuda_check(cudaMallocManaged(&edges, sizeof(int) * host_edges.size()), "allocate edges");
    std::copy(host_nodes.begin(), host_nodes.end(), nodes);
    std::copy(host_edges.begin(), host_edges.end(), edges);
    {
        ShuffledGraph graph(nodes, edges, host_nodes.size(), host_edges.size(), 0);
        std::set<std::vector<int>> permutations;
        for (unsigned seed = 1; seed <= 10; ++seed) {
            graph.prepare(seed);
            std::vector<Node> result_nodes(host_nodes.size());
            std::vector<int> result_edges(host_edges.size()), mapping;
            shuffle_cuda_check(cudaMemcpy(result_nodes.data(), graph.nodes(), sizeof(Node) * result_nodes.size(), cudaMemcpyDeviceToHost), "read nodes");
            shuffle_cuda_check(cudaMemcpy(result_edges.data(), graph.edges(), sizeof(int) * result_edges.size(), cudaMemcpyDeviceToHost), "read edges");
            for (size_t old = 0; old < host_nodes.size(); ++old) mapping.push_back(graph.mapped(old));
            std::set<int> ids(mapping.begin(), mapping.end());
            assert(ids.size() == host_nodes.size() && *ids.begin() == 0 && *ids.rbegin() == 4);
            permutations.insert(mapping);
            for (size_t old = 0; old < host_nodes.size(); ++old) {
                Node before = host_nodes[old], after = result_nodes[mapping[old]];
                assert(before.length == after.length);
                for (int j = 0; j < before.length; ++j)
                    assert(result_edges[after.start + j] == mapping[host_edges[before.start + j]]);
            }
        }
        assert(permutations.size() > 1);
    }
    shuffle_cuda_check(cudaFree(nodes), "free nodes");
    shuffle_cuda_check(cudaFree(edges), "free edges");
}
