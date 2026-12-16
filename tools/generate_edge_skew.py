#!/usr/bin/env python3
"""Generate three equal-work, three-level BFS graphs in the repository CSR format."""

import sys
from pathlib import Path

VERTICES = 83968
EDGES = 8 * VERTICES
FRONTIER = 1024
LAST = VERTICES - FRONTIER - 1


def distribute(total, count):
    q, r = divmod(total, count)
    return [q + (i < r) for i in range(count)]


def degrees(kind):
    if kind == "uniform":
        middle = distribute(LAST, FRONTIER)
    elif kind == "moderate":
        middle = [3000] * 16 + distribute(LAST - 16 * 3000, FRONTIER - 16)
    elif kind == "hub":
        middle = [75000] + distribute(LAST - 75000, FRONTIER - 1)
    else:
        raise ValueError(f"unknown distribution: {kind}")
    return [FRONTIER] + middle + distribute(EDGES - FRONTIER - LAST, LAST)


def write_graph(path, kind):
    d = degrees(kind)
    if len(d) != VERTICES or sum(d) != EDGES or sum(d[1:FRONTIER + 1]) != LAST:
        raise ValueError("invalid graph degree distribution")
    with path.open("x") as out:
        out.write(f"{VERTICES} {EDGES} 0\n")
        offset = 0
        for degree in d:
            out.write(f"{offset} {degree}\n")
            offset += degree
        for neighbor in range(1, FRONTIER + 1):
            out.write(f"{neighbor} 1\n")
        for neighbor in range(FRONTIER + 1, VERTICES):
            out.write(f"{neighbor} 1\n")
        for degree in d[FRONTIER + 1:]:
            for neighbor in range(degree):
                out.write(f"{neighbor} 1\n")


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: generate_edge_skew.py OUTPUT_DIRECTORY")
    output = Path(sys.argv[1])
    output.mkdir(parents=True, exist_ok=False)
    for kind in ("uniform", "moderate", "hub"):
        write_graph(output / f"{kind}.txt", kind)


if __name__ == "__main__":
    main()
