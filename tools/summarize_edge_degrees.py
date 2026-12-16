#!/usr/bin/env python3
import csv
import sys
from pathlib import Path

THRESHOLD = 2048


def summarize(path):
    with path.open() as file:
        vertices, edges, source = map(int, file.readline().split())
        if vertices <= 0 or edges < 0 or not 0 <= source < vertices:
            raise ValueError(f"{path}: invalid CSR header")
        offset = maximum = count = heavy_edges = 0
        source_degree = None
        for vertex in range(vertices):
            start, degree = map(int, file.readline().split())
            if start != offset or degree < 0 or offset + degree > edges:
                raise ValueError(f"{path}: invalid CSR offset or degree at vertex {vertex}")
            offset += degree
            maximum = max(maximum, degree)
            if vertex == source:
                source_degree = degree
            if degree >= THRESHOLD:
                count += 1
                heavy_edges += degree
        if offset != edges:
            raise ValueError(f"{path}: degree sum does not match edge count")
    return dict(dataset=path.stem, vertices=vertices, edges=edges, source=source,
                source_degree=source_degree, maximum_degree=maximum,
                threshold=THRESHOLD, high_degree_vertices=count, high_degree_edges=heavy_edges,
                high_degree_edge_pct=100 * heavy_edges / edges if edges else 0)


def main(paths):
    rows = [summarize(path) for path in paths]
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: summarize_edge_degrees.py CSR [CSR ...]")
    main([Path(arg) for arg in sys.argv[1:]])
