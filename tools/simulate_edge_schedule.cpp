#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

constexpr int ctas = 82;
constexpr int chunk = 1024;
constexpr int threshold = 2048;
constexpr int vertices_expected = 83968;
constexpr int middle_end = 1025;
using Loads = std::array<std::uint64_t, ctas>;

std::vector<int> read_degrees(const std::string& path) {
    std::ifstream in(path);
    int vertices, edges, source;
    if (!(in >> vertices >> edges >> source) || vertices != vertices_expected || source != 0)
        throw std::runtime_error("invalid controlled graph header: " + path);
    std::vector<int> degree(vertices);
    int expected = 0;
    for (int i = 0; i < vertices; ++i) {
        int offset;
        if (!(in >> offset >> degree[i]) || offset != expected || degree[i] < 0 ||
            degree[i] > edges - expected)
            throw std::runtime_error("invalid CSR degrees: " + path);
        expected += degree[i];
    }
    if (expected != edges) throw std::runtime_error("invalid edge count: " + path);
    return degree;
}

int level_of(int vertex) {
    return vertex == 0 ? 0 : (vertex < middle_end ? 1 : 2);
}

std::uint64_t maximum(const Loads& loads) {
    return *std::max_element(loads.begin(), loads.end());
}

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: simulate_edge_schedule CSR [CSR ...]");
        std::cout << "graph,seed,level,frontier,high_vertices,edges,original_max,fixed_max,rotating_max,least_max\n";
        for (int arg = 1; arg < argc; ++arg) {
            std::string path(argv[arg]);
            auto degree = read_degrees(path);
            auto start = path.find_last_of('/');
            auto end = path.find_last_of('.');
            std::string graph = path.substr(start == std::string::npos ? 0 : start + 1,
                                            end - (start == std::string::npos ? 0 : start + 1));
            for (int seed = 1; seed <= 5; ++seed) {
                std::vector<int> order(vertices_expected);
                std::iota(order.begin(), order.end(), 0);
                std::mt19937 rng(seed);
                std::shuffle(order.begin(), order.end(), rng);
                std::array<Loads, 3> baseline{}, ordinary{};
                std::array<std::vector<int>, 3> high;
                std::array<int, 3> frontier{};
                for (int id = 0; id < vertices_expected; ++id) {
                    int old = order[id], level = level_of(old), block = id / chunk;
                    ++frontier[level];
                    baseline[level][block] += degree[old];
                    if (degree[old] >= threshold) high[level].push_back(degree[old]);
                    else ordinary[level][block] += degree[old];
                }
                for (int level = 0; level < 3; ++level) {
                    auto fixed = ordinary[level], rotating = ordinary[level], least = ordinary[level];
                    using Item = std::pair<std::uint64_t, int>;
                    std::priority_queue<Item, std::vector<Item>, std::greater<Item>> heap;
                    for (int cta = 0; cta < ctas; ++cta) heap.emplace(least[cta], cta);
                    for (std::size_t item = 0; item < high[level].size(); ++item) {
                        int degree_left = high[level][item];
                        for (int index = 0; degree_left > 0; ++index) {
                            int amount = std::min(chunk, degree_left);
                            fixed[index % ctas] += amount;
                            rotating[(item + index) % ctas] += amount;
                            auto [load, cta] = heap.top();
                            heap.pop();
                            least[cta] = load + amount;
                            heap.emplace(least[cta], cta);
                            degree_left -= amount;
                        }
                    }
                    auto total = std::accumulate(baseline[level].begin(), baseline[level].end(), std::uint64_t{});
                    if (std::accumulate(fixed.begin(), fixed.end(), std::uint64_t{}) != total ||
                        std::accumulate(rotating.begin(), rotating.end(), std::uint64_t{}) != total ||
                        std::accumulate(least.begin(), least.end(), std::uint64_t{}) != total)
                        throw std::runtime_error("edge conservation failed");
                    std::cout << graph << ',' << seed << ',' << level << ',' << frontier[level] << ','
                              << high[level].size() << ',' << total << ',' << maximum(baseline[level]) << ','
                              << maximum(fixed) << ',' << maximum(rotating) << ',' << maximum(least) << '\n';
                }
            }
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
