#!/usr/bin/env python3
import csv
import random
import sys
from pathlib import Path


def sources(path):
    with path.open() as file:
        vertices, edges, source = map(int, file.readline().split())
        if vertices < 5 or edges < 0 or not 0 <= source < vertices:
            raise ValueError(f"{path}: invalid CSR header")
        degrees, offset = [], 0
        for vertex in range(vertices):
            start, degree = map(int, file.readline().split())
            if start != offset or degree < 0 or offset + degree > edges:
                raise ValueError(f"{path}: invalid CSR offset at vertex {vertex}")
            offset += degree
            degrees.append(degree)
        if offset != edges:
            raise ValueError(f"{path}: degree sum mismatch")
    if degrees[source] != max(degrees):
        raise ValueError(f"{path}: original source is not maximum-degree")
    median = sorted(degrees)[(vertices - 1) // 2]
    median_vertex = degrees.index(median)
    rng = random.Random(42)
    chosen = {source, median_vertex}
    selections = [("maximum", source), ("median", median_vertex)]
    while len(selections) < 5:
        vertex = rng.randrange(vertices)
        if vertex not in chosen:
            chosen.add(vertex)
            selections.append((f"random{len(selections) - 1}", vertex))
    return [dict(dataset=path.stem, kind=kind, source=vertex, degree=degrees[vertex])
            for kind, vertex in selections]


def main(paths):
    rows = [row for path in paths for row in sources(path)]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: select_edge_sources.py CSR [CSR ...]")
    main([Path(arg) for arg in sys.argv[1:]])
