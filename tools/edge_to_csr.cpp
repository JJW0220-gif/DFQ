#include <algorithm>
#include <climits>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

int main(int argc, char **argv) {
    try {
        if (argc != 6) {
            throw std::runtime_error(
                "usage: edge_to_csr OUTPUT directed|undirected edge|matrix "
                "VERTICES_OR_0 SEED < input");
        }
        const std::string output = argv[1], direction = argv[2], format = argv[3];
        if (direction != "directed" && direction != "undirected")
            throw std::runtime_error("invalid direction");
        if (format != "edge" && format != "matrix")
            throw std::runtime_error("invalid input format");
        const int fixed_vertices = std::stoi(argv[4]);
        const unsigned long seed = std::stoul(argv[5]);
        if (fixed_vertices < 0 || seed > UINT32_MAX)
            throw std::runtime_error("invalid vertex count or seed");
        if (std::ifstream(output).good() || std::ifstream(output + ".tmp").good())
            throw std::runtime_error("output or temporary output already exists");

        std::unordered_map<int64_t, int> ids;
        std::vector<std::pair<int, int>> edges;
        int vertices = fixed_vertices;
        bool matrix_dimensions_read = false;
        int64_t expected_edges = -1;
        auto id = [&](int64_t label) {
            if (fixed_vertices) {
                if (format == "matrix") --label;
                if (label < 0 || label >= fixed_vertices)
                    throw std::runtime_error("vertex outside declared range");
                return static_cast<int>(label);
            }
            auto it = ids.find(label);
            if (it != ids.end()) return it->second;
            if (vertices == INT_MAX) throw std::runtime_error("too many vertices");
            int result = vertices++;
            ids.emplace(label, result);
            return result;
        };
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty() || line[0] == '#' || line[0] == '%') continue;
            std::istringstream input(line);
            int64_t a, b;
            if (!(input >> a >> b)) throw std::runtime_error("invalid input line: " + line);
            if (format == "matrix" && !matrix_dimensions_read) {
                if (!(input >> expected_edges) || a != fixed_vertices || b != fixed_vertices)
                    throw std::runtime_error("invalid matrix dimensions");
                matrix_dimensions_read = true;
                continue;
            }
            int u = id(a), v = id(b);
            edges.emplace_back(u, v);
        }
        if (std::cin.bad()) throw std::runtime_error("input read failed");
        if (format == "matrix" && (!matrix_dimensions_read ||
            expected_edges != static_cast<int64_t>(edges.size())))
            throw std::runtime_error("matrix entry count mismatch");
        if (!vertices || edges.empty()) throw std::runtime_error("empty graph");
        if (edges.size() > static_cast<size_t>(INT_MAX) / (direction == "undirected" ? 2 : 1))
            throw std::runtime_error("edge count exceeds 32-bit BFS limit");

        std::vector<int> permutation(vertices);
        std::iota(permutation.begin(), permutation.end(), 0);
        std::mt19937 rng(static_cast<uint32_t>(seed));
        std::shuffle(permutation.begin(), permutation.end(), rng);
        std::vector<int> offsets(static_cast<size_t>(vertices) + 1, 0);
        for (auto [u, v] : edges) {
            ++offsets[permutation[u] + 1];
            if (direction == "undirected" && u != v) ++offsets[permutation[v] + 1];
        }
        int source = 0;
        for (int i = 1; i < vertices; ++i)
            if (offsets[i + 1] > offsets[source + 1]) source = i;
        std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
        std::vector<int> neighbors(offsets.back());
        std::vector<int> next(offsets.begin(), offsets.end());
        for (auto [u, v] : edges) {
            u = permutation[u];
            v = permutation[v];
            neighbors[next[u]++] = v;
            if (direction == "undirected" && u != v) neighbors[next[v]++] = u;
        }
        std::ofstream out(output + ".tmp", std::ios::binary);
        if (!out) throw std::runtime_error("cannot create output");
        out << vertices << ' ' << neighbors.size() << ' ' << source << '\n';
        for (int i = 0; i < vertices; ++i)
            out << offsets[i] << ' ' << offsets[i + 1] - offsets[i] << '\n';
        for (int v : neighbors) out << v << " 1\n";
        out.close();
        if (!out) throw std::runtime_error("writing output failed");
        if (std::rename((output + ".tmp").c_str(), output.c_str()) != 0)
            throw std::runtime_error("renaming output failed");
        std::cerr << output << ": " << vertices << " vertices, " << edges.size()
                  << " input edges, " << neighbors.size() << " CSR edges, source "
                  << source << '\n';
    } catch (const std::exception &error) {
        std::cerr << "edge_to_csr: " << error.what() << '\n';
        return 1;
    }
}
