#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr int blocks = 82;
constexpr int threads = 1024;
constexpr int stride = blocks * threads;

struct Graph {
    std::vector<int> offsets;
    std::vector<int> edges;
    int source = 0;
};

int bounded(std::mt19937& rng, int bound) {
    return static_cast<int>(rng() % static_cast<unsigned>(bound));
}

Graph generate(int n, int family, unsigned seed) {
    std::mt19937 rng(seed);
    Graph g;
    g.offsets.reserve(n + 1);
    g.offsets.push_back(0);
    for (int v = 0; v < n; ++v) {
        int degree = family == 3 && v % 100 == 0 ? 128 : 8;
        if (family == 4 && v == 0) degree = n - 1;
        for (int j = 0; j < degree; ++j) {
            int dst;
            if (family == 4 && v == 0) dst = j + 1;
            else if (family == 1 && j < 7)
                dst = (v + 1 + bounded(rng, std::min(n - 1, 512))) % n;
            else if (family == 2 && j < 7) {
                int begin = (v / 1024) * 1024;
                dst = begin + bounded(rng, std::min(1024, n - begin));
            } else if (family == 4 && j == 0) dst = 0;
            else dst = bounded(rng, n);
            g.edges.push_back(dst);
        }
        g.offsets.push_back(static_cast<int>(g.edges.size()));
    }
    return g;
}

void write_graph(const fs::path& path, const Graph& g) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("cannot create " + path.string());
    int n = static_cast<int>(g.offsets.size()) - 1;
    out << n << ' ' << g.edges.size() << ' ' << g.source << '\n';
    for (int i = 0; i < n; ++i)
        out << g.offsets[i] << ' ' << g.offsets[i + 1] - g.offsets[i] << '\n';
    for (int v : g.edges) out << v << " 1\n";
    if (!out) throw std::runtime_error("cannot write " + path.string());
}

Graph read_graph(const fs::path& path) {
    std::ifstream in(path);
    int n, m, source;
    if (!(in >> n >> m >> source) || n <= 0 || m < 0 || source < 0 || source >= n)
        throw std::runtime_error("invalid CSR header: " + path.string());
    Graph g;
    g.source = source;
    g.offsets.reserve(n + 1);
    int expected = 0;
    for (int i = 0; i < n; ++i) {
        int offset, degree;
        if (!(in >> offset >> degree) || offset != expected || degree < 0 || degree > m - expected)
            throw std::runtime_error("invalid CSR offsets: " + path.string());
        g.offsets.push_back(offset);
        expected += degree;
    }
    if (expected != m) throw std::runtime_error("CSR edge count mismatch: " + path.string());
    g.offsets.push_back(m);
    g.edges.reserve(m);
    for (int i = 0; i < m; ++i) {
        int dst, weight;
        if (!(in >> dst >> weight) || dst < 0 || dst >= n)
            throw std::runtime_error("invalid CSR edge: " + path.string());
        g.edges.push_back(dst);
    }
    return g;
}

std::vector<int> distances(const Graph& g) {
    int n = static_cast<int>(g.offsets.size()) - 1;
    std::vector<int> d(n, -1), q;
    q.reserve(n);
    d[g.source] = 0;
    q.push_back(g.source);
    for (size_t i = 0; i < q.size(); ++i) {
        int v = q[i];
        for (int e = g.offsets[v]; e < g.offsets[v + 1]; ++e) {
            int u = g.edges[e];
            if (d[u] < 0) {
                d[u] = d[v] + 1;
                q.push_back(u);
            }
        }
    }
    return d;
}

struct Loads {
    std::array<std::uint64_t, blocks> scan{}, frontier{}, edges{};
};

struct Score {
    std::uint64_t total = 0;
    std::uint64_t maximum = 0;
    int active = 0;
    double idle = 0;
};

Score score(const std::array<std::uint64_t, blocks>& values) {
    Score s;
    for (auto v : values) {
        s.total += v;
        s.maximum = std::max(s.maximum, v);
        s.active += v != 0;
    }
    if (s.maximum) s.idle = 1.0 - static_cast<double>(s.total) / (blocks * s.maximum);
    return s;
}

int owner(int id, int n, bool adaptive) {
    if (adaptive && n <= stride)
        return static_cast<int>(((static_cast<std::int64_t>(id) + 1) * blocks - 1) / n);
    return (id / threads) % blocks;
}

void measure(const Graph& g, const std::string& name, const std::string& family,
             unsigned graph_seed, int permutation_seed, std::ostream& out,
             std::ostream& per_level) {
    const int n = static_cast<int>(g.offsets.size()) - 1;
    auto distance = distances(g);
    int max_level = *std::max_element(distance.begin(), distance.end());
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(permutation_seed);
    std::shuffle(order.begin(), order.end(), rng);
    for (bool adaptive : {false, true}) {
        std::vector<Loads> levels(max_level + 1);
        std::array<std::uint64_t, blocks> scan{};
        for (int id = 0; id < n; ++id) {
            int old = order[id];
            int cta = owner(id, n, adaptive);
            ++scan[cta];
            int level = distance[old];
            int degree = g.offsets[old + 1] - g.offsets[old];
            if (level >= 0 && degree > 0) {
                ++levels[level].frontier[cta];
                levels[level].edges[cta] += degree;
            }
        }
        auto scan_score = score(scan);
        std::uint64_t edge_total = 0, edge_max_sum = 0, frontier_total = 0, frontier_max_sum = 0;
        std::uint64_t core_edge_total = 0, core_edge_max_sum = 0;
        int core_levels = 0, min_active = blocks, max_active = 0;
        for (int level = 0; level <= max_level; ++level) {
            auto f = score(levels[level].frontier);
            auto e = score(levels[level].edges);
            frontier_total += f.total;
            frontier_max_sum += f.maximum;
            edge_total += e.total;
            edge_max_sum += e.maximum;
            if (f.total >= blocks) {
                core_edge_total += e.total;
                core_edge_max_sum += e.maximum;
                ++core_levels;
            }
            if (e.total) {
                min_active = std::min(min_active, e.active);
                max_active = std::max(max_active, e.active);
            }
            per_level << name << ',' << permutation_seed << ',' << (adaptive ? "adaptive" : "original")
                      << ',' << level << ',' << f.total << ',' << f.active << ',' << f.maximum << ',';
            if (f.maximum) per_level << f.idle;
            per_level << ',' << e.total << ',' << e.active << ',' << e.maximum << ',';
            if (e.maximum) per_level << e.idle;
            per_level << '\n';
        }
        auto aggregate = [](std::uint64_t total, std::uint64_t max_sum) {
            return max_sum ? 1.0 - static_cast<double>(total) / (blocks * max_sum) : 0.0;
        };
        out << name << ',' << family << ',' << graph_seed << ',' << n << ',' << g.edges.size()
            << ',' << std::count_if(distance.begin(), distance.end(), [](int d) { return d >= 0; })
            << ',' << max_level + 1 << ',' << permutation_seed << ','
            << (adaptive ? "adaptive" : "original") << ',' << scan_score.active << ','
            << scan_score.maximum << ',' << scan_score.idle << ',' << frontier_total << ',';
        if (frontier_max_sum) out << aggregate(frontier_total, frontier_max_sum);
        out << ',' << edge_total << ',';
        if (edge_max_sum) out << aggregate(edge_total, edge_max_sum);
        out << ',' << core_levels << ',';
        if (core_edge_max_sum) out << aggregate(core_edge_total, core_edge_max_sum);
        out << ',';
        if (edge_max_sum) out << min_active << ',' << max_active;
        else out << ',';
        out << '\n';
    }
}

void self_test() {
    for (int n : {1, 81, 82, 83, 1024, 14000, stride - 1, stride, stride + 1, stride * 2 + 1}) {
        std::array<std::uint64_t, blocks> a{}, b{};
        for (int i = 0; i < n; ++i) {
            ++a[owner(i, n, false)];
            ++b[owner(i, n, true)];
        }
        if (std::accumulate(a.begin(), a.end(), std::uint64_t{}) != static_cast<unsigned>(n) ||
            std::accumulate(b.begin(), b.end(), std::uint64_t{}) != static_cast<unsigned>(n))
            throw std::runtime_error("owner test failed");
        if (n <= stride && *std::max_element(b.begin(), b.end()) - *std::min_element(b.begin(), b.end()) > 1)
            throw std::runtime_error("balanced range test failed");
        if (n > stride && a != b) throw std::runtime_error("large path mismatch");
    }
    std::array<std::uint64_t, blocks> all{};
    all.fill(3);
    if (score(all).idle != 0) throw std::runtime_error("equal load test failed");
    all.fill(0);
    all[0] = 1;
    if (std::abs(score(all).idle - 81.0 / 82) > 1e-12)
        throw std::runtime_error("single CTA test failed");
    Graph g{{0, 2, 3, 4, 4}, {1, 2, 3, 3}};
    if (distances(g) != std::vector<int>({0, 1, 1, 2}))
        throw std::runtime_error("BFS test failed");
    std::cout << "load imbalance self-test passed\n";
}

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--self-test") {
            self_test();
            return 0;
        }
        bool input_mode = argc == 4 && std::string(argv[1]) == "--input";
        if (argc != 2 && !input_mode)
            throw std::runtime_error("usage: load_imbalance OUTPUT_DIRECTORY | --input CSR OUTPUT_DIRECTORY | --self-test");
        fs::path outdir(input_mode ? argv[3] : argv[1]);
        if (fs::exists(outdir)) throw std::runtime_error("output directory already exists");
        fs::create_directories(outdir / "graphs");
        std::ofstream summary(outdir / "measurements.csv"), levels(outdir / "levels.csv");
        if (!summary || !levels) throw std::runtime_error("cannot create CSV outputs");
        summary << "graph,family,graph_seed,vertices,edges,reachable,levels,permutation_seed,mode,"
                   "scan_active,scan_max,scan_idle,frontier_total,frontier_idle,edge_total,edge_idle,"
                   "wide_levels,wide_edge_idle,edge_active_min,edge_active_max\n";
        levels << "graph,permutation_seed,mode,level,frontier_total,frontier_active,frontier_max,"
                  "frontier_idle,edge_total,edge_active,edge_max,edge_idle\n";
        summary << std::setprecision(12);
        levels << std::setprecision(12);
        if (input_mode) {
            Graph g = read_graph(argv[2]);
            for (int seed = 1; seed <= 5; ++seed)
                measure(g, fs::path(argv[2]).stem().string(), "input", 0, seed, summary, levels);
            if (!summary || !levels) throw std::runtime_error("cannot write CSV outputs");
            return 0;
        }
        const std::array<int, 10> sizes{512, 4096, 14000, 32768, 83967, 83968, 83969, 100000, 160000, 262144};
        const std::array<const char*, 5> names{"random8", "local8", "community8", "hubs", "star"};
        for (int family = 0; family < static_cast<int>(names.size()); ++family) {
            for (int n : sizes) {
                unsigned graph_seed = 17000 + family * 1000000 + n;
                std::string name = std::string(names[family]) + "-" + std::to_string(n);
                Graph g = generate(n, family, graph_seed);
                write_graph(outdir / "graphs" / (name + ".txt"), g);
                for (int seed = 1; seed <= 5; ++seed)
                    measure(g, name, names[family], graph_seed, seed, summary, levels);
                if (!summary || !levels) throw std::runtime_error("cannot write CSV outputs");
                std::cout << name << " complete\n" << std::flush;
            }
        }
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
