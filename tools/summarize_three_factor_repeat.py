#!/usr/bin/env python3
import csv
import re
import statistics
import sys
from pathlib import Path

from summarize_three_factor import DATASETS, VERSIONS, parse_log, reduction


def summarize(out, previous):
    with (out / "graphs.csv").open(newline="") as file:
        graphs = list(csv.DictReader(file))
    if [g["graph"] for g in graphs] != list(DATASETS) or any(g["group"] != "dataset" for g in graphs):
        raise ValueError("invalid dataset manifest")
    with (previous / "graph-results.csv").open(newline="") as file:
        old = {r["graph"]: r for r in csv.DictReader(file) if r["group"] == "dataset"}
    with (previous / "samples.csv").open(newline="") as file:
        old_fingerprints = {(r["graph"], r["version"], r["seed"]): r["fingerprint"]
                            for r in csv.DictReader(file) if r["graph"] in DATASETS}
    if set(old) != set(DATASETS) or len(old_fingerprints) != 8 * 8 * 100:
        raise ValueError("incomplete previous results")
    results, samples, model = [], [], None
    for graph in graphs:
        name = graph["graph"]
        if any(graph[k] != old[name][k] for k in ("graph", "group", "input", "vertices", "edges", "source", "max_degree")):
            raise ValueError(f"{name}: graph metadata mismatch")
        gpu_ref = fingerprints_ref = bfs_ref = None
        times = {}
        for version in VERSIONS:
            log = (out / f"{name}.{version}.log").read_text()
            gpu, fingerprints, timing, bfs = parse_log(log, name, version)
            if gpu_ref is not None and gpu != gpu_ref:
                raise ValueError(f"{name}/{version}: GPU mismatch")
            if model is not None and model != (gpu[0], gpu[2]):
                raise ValueError(f"{name}/{version}: GPU model or driver mismatch")
            gpu_ref, model = gpu, (gpu[0], gpu[2])
            if fingerprints_ref is not None and fingerprints != fingerprints_ref:
                raise ValueError(f"{name}/{version}: permutation mismatch")
            if any(old_fingerprints.get((name, version, seed)) != fingerprint for seed, fingerprint in fingerprints):
                raise ValueError(f"{name}/{version}: previous permutation mismatch")
            if bfs_ref is not None and bfs != bfs_ref:
                raise ValueError(f"{name}/{version}: BFS reachability mismatch")
            if (bfs[1] != (old[name]["reachable"], graph["vertices"]) or bfs[0] != old[name]["distance"] or
                    not re.search(rf"^Source  :\s+{int(graph['source'])}$", log, re.M)):
                raise ValueError(f"{name}/{version}: source or BFS result mismatch")
            if version in ("fast", "scan_fast", "fast_level", "all"):
                path = "original" if int(graph["max_degree"]) < 2048 else "adaptive"
                if f"- Edge graph path = {path}\n" not in log:
                    raise ValueError(f"{name}/{version}: incorrect fast path")
            fingerprints_ref, bfs_ref = fingerprints, bfs
            times[version] = statistics.mean(timing)
            samples.extend(dict(graph=name, version=version, seed=seed, fingerprint=fingerprint,
                                kernel_ms=elapsed)
                           for (seed, fingerprint), elapsed in zip(fingerprints, timing))
        with (previous / f"{name}.gpu.csv").open(newline="") as file:
            previous_gpu = list(csv.DictReader(file, skipinitialspace=True))
        if len(previous_gpu) != 1 or (previous_gpu[0]["name"], previous_gpu[0]["driver_version"]) != model:
            raise ValueError(f"{name}: previous GPU model or driver mismatch")
        row = dict(graph)
        row.update(reachable=bfs[1][0], distance=bfs[0])
        row.update(times)
        row.update({f"{v}_pct": reduction(times["base"], times[v]) for v in VERSIONS[1:]})
        results.append(row)
    for filename, rows in (("graph-results.csv", results), ("samples.csv", samples)):
        with (out / filename).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("| 圖 | Base | A | F | K | A+F | A+K | F+K | A+F+K | 全部相對 Base |")
    print("| --- |" + " ---: |" * 9)
    for row in results:
        print(f"| {row['graph']} | " + " | ".join(f"{row[v]:.6f}" for v in VERSIONS) +
              f" | {row['all_pct']:+.2f}% |")
    print(f"\nGPU: {model[0]}, driver {model[1]}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: summarize_three_factor_repeat.py RESULTS_DIRECTORY PREVIOUS_DIRECTORY")
    summarize(Path(sys.argv[1]), Path(sys.argv[2]))
