#include <fstream>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    if (argc != 2) {
        std::cerr << "usage: verify_csr FILE\n";
        return 1;
    }
    std::ifstream in(argv[1]);
    int vertices, edges, source;
    if (!(in >> vertices >> edges >> source) || vertices <= 0 || edges < 0 ||
        source < 0 || source >= vertices) {
        std::cerr << "invalid header\n";
        return 1;
    }
    long long offset = 0;
    for (int i = 0; i < vertices; ++i) {
        int start, length;
        if (!(in >> start >> length) || start != offset || length < 0 ||
            offset + length > edges) {
            std::cerr << "invalid vertex entry " << i << '\n';
            return 1;
        }
        offset += length;
    }
    if (offset != edges) {
        std::cerr << "edge count does not match offsets\n";
        return 1;
    }
    for (int i = 0; i < edges; ++i) {
        int vertex, weight;
        if (!(in >> vertex >> weight) || vertex < 0 || vertex >= vertices) {
            std::cerr << "invalid edge entry " << i << '\n';
            return 1;
        }
    }
    std::string extra;
    if (in >> extra || in.bad()) {
        std::cerr << "unexpected trailing data or read failure\n";
        return 1;
    }
    std::cout << argv[1] << ": OK (" << vertices << " vertices, "
              << edges << " edges, source " << source << ")\n";
}
