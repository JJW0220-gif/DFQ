#!/usr/bin/env python3
import csv
import math
import re
import statistics
import sys
from pathlib import Path

DATASETS = ("amazon0302", "appu", "com-lj", "com-orkut", "graph500-scale18-ef16",
            "soc-catster", "web-BerkStan", "web-Google")
VERSIONS = ("base", "scan", "fast", "level", "scan_fast", "scan_level", "fast_level", "all")
FIELDS = ("graph", "group", "input", "vertices", "edges", "source", "max_degree")


def graph_info(name, group, path):
    with path.open() as file:
        vertices, edges, source = map(int, file.readline().split())
        if vertices <= 0 or edges < 0 or not 0 <= source < vertices:
            raise ValueError(f"{path}: invalid header")
        offset = maximum = 0
        for _ in range(vertices):
            start, degree = map(int, file.readline().split())
            if start != offset or degree < 0:
                raise ValueError(f"{path}: invalid CSR degrees")
            offset += degree
            maximum = max(maximum, degree)
        if offset != edges:
            raise ValueError(f"{path}: inconsistent edge count")
    return dict(graph=name, group=group, input=str(path), vertices=vertices,
                edges=edges, source=source, max_degree=maximum)


def prepare(out):
    with Path("results/load-imbalance-20261215/graph-summary.csv").open(newline="") as file:
        graphs = list(csv.DictReader(file))
    if len(graphs) != 50 or len({r["graph"] for r in graphs}) != 50:
        raise ValueError("expected 50 unique synthetic graphs")
    entries = [graph_info(name, "dataset", Path(f"datasets/csr/{name}.txt")) for name in DATASETS]
    for row in graphs:
        name = row["graph"]
        info = graph_info(name, row["family"], Path(f"results/load-imbalance-20261215/graphs/{name}.txt"))
        if info["vertices"] != int(row["vertices"]) or info["edges"] != int(row["edges"]):
            raise ValueError(f"{name}: corpus metadata mismatch")
        entries.append(info)
    if len({r["graph"] for r in entries}) != 58:
        raise ValueError("graph names must be unique")
    with (out / "graphs.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(entries)


def parse_log(log, graph, version, n=100):
    identity = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
    gpu = tuple(x.strip() for x in identity.group(1).split(",")) if identity else ()
    if len(gpu) != 3 or not all(gpu):
        raise ValueError(f"{graph}/{version}: invalid GPU")
    fingerprints = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
    if ([int(seed) for seed, _ in fingerprints] != list(range(1, n + 1)) or
            len({f for _, f in fingerprints}) != n):
        raise ValueError(f"{graph}/{version}: invalid permutations")
    timing = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
    distance = re.findall(r"^- Dist  = (\d+)$", log, re.M)
    reach = re.findall(r"^- Touch = [\d.eE+-]+ % \((\d+) / (\d+)\)$", log, re.M)
    if (len(timing) != n or not all(math.isfinite(t) and t > 0 for t in timing) or
            len(distance) != n or len(set(distance)) != 1 or len(reach) != n or len(set(reach)) != 1 or
            len(re.findall(r"^- Error = 0$", log, re.M)) != n or
            not re.search(rf"^- Repeat = {n}, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
        raise ValueError(f"{graph}/{version}: invalid BFS or timing")
    return gpu, fingerprints, timing, (distance[0], reach[0])


def reduction(before, after):
    return (1 - after / before) * 100


def summarize(out):
    with (out / "graphs.csv").open(newline="") as file:
        graphs = list(csv.DictReader(file))
    if len(graphs) != 58 or len({g["graph"] for g in graphs}) != 58:
        raise ValueError("expected 58 unique graphs")
    results, samples = [], []
    model = None
    for graph in graphs:
        name = graph["graph"]
        reference = gpu_reference = bfs_reference = None
        times = {}
        for version in VERSIONS:
            log = (out / f"{name}.{version}.log").read_text()
            gpu, fingerprints, timing, bfs = parse_log(log, name, version)
            if (gpu_reference is not None and gpu != gpu_reference) or (model is not None and model != (gpu[0], gpu[2])):
                raise ValueError(f"{name}/{version}: GPU mismatch")
            gpu_reference, model = gpu, (gpu[0], gpu[2])
            if reference is not None and fingerprints != reference:
                raise ValueError(f"{name}/{version}: permutation mismatch")
            if bfs_reference is not None and bfs != bfs_reference:
                raise ValueError(f"{name}/{version}: BFS reachability mismatch")
            if bfs[1][1] != graph["vertices"] or not re.search(rf"^Source  :\s+{int(graph['source'])}$", log, re.M):
                raise ValueError(f"{name}/{version}: graph or source mismatch")
            if version in ("fast", "scan_fast", "fast_level", "all"):
                path = "original" if int(graph["max_degree"]) < 2048 else "adaptive"
                if f"- Edge graph path = {path}\n" not in log:
                    raise ValueError(f"{name}/{version}: incorrect fast path")
            reference, bfs_reference = fingerprints, bfs
            times[version] = statistics.mean(timing)
            samples.extend(dict(graph=name, version=version, seed=i + 1,
                                fingerprint=fingerprints[i][1], kernel_ms=t)
                           for i, t in enumerate(timing))
        row = dict(graph)
        row.update(reachable=bfs[1][0], distance=bfs[0])
        row.update({version: times[version] for version in VERSIONS})
        row.update({f"{v}_pct": reduction(times["base"], times[v]) for v in VERSIONS[1:]})
        for factor, alone, without in (("scan", "scan", "fast_level"), ("fast", "fast", "scan_level"),
                                        ("level", "level", "scan_fast")):
            row[f"{factor}_alone_pct"] = reduction(times["base"], times[alone])
            row[f"{factor}_on_others_pct"] = reduction(times[without], times["all"])
        results.append(row)
    for filename, rows in (("graph-results.csv", results), ("samples.csv", samples)):
        with (out / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("| Graph | Base | Scan | Fast | Level | Scan+Fast | Scan+Level | Fast+Level | All | All reduction |")
    print("| --- |" + " ---: |" * 9)
    for row in results:
        print(f"| {row['graph']} | " + " | ".join(f"{row[v]:.6f}" for v in VERSIONS) +
              f" | {row['all_pct']:+.2f}% |")
    print(f"\nGPU: {model[0]}, driver {model[1]}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "summarize"):
        raise SystemExit("usage: summarize_three_factor.py prepare|summarize RESULTS_DIRECTORY")
    (prepare if sys.argv[1] == "prepare" else summarize)(Path(sys.argv[2]))
