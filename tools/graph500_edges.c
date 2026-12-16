#include "make_graph.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>

int main(void) {
    const int scale = 18;
    const int64_t requested = INT64_C(16) << scale;
    int64_t count;
    packed_edge *edges;
    make_graph(scale, requested, 1, 2, &count, &edges);
    if (count != requested || !edges) {
        fprintf(stderr, "Graph500 generation failed\n");
        free(edges);
        return 1;
    }
    for (int64_t i = 0; i < count; ++i) {
        if (printf("%" PRId64 " %" PRId64 "\n",
                   get_v0_from_edge(&edges[i]), get_v1_from_edge(&edges[i])) < 0) {
            fprintf(stderr, "Graph500 output failed\n");
            free(edges);
            return 1;
        }
    }
    free(edges);
    return fflush(stdout) == 0 ? 0 : 1;
}
