#!/usr/bin/env python3
import csv
import math
import re
import statistics
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize_synthetic_scans.py RESULTS_DIRECTORY")
out = Path(sys.argv[1])
corpus = Path("results/load-imbalance-20261215")
with (corpus / "graph-summary.csv").open(newline="") as file:
    graphs = list(csv.DictReader(file))
if len(graphs) != 50 or len({r["graph"] for r in graphs}) != 50:
    raise ValueError("expected 50 unique graph summaries")
versions = ("original", "adaptive", "adaptive_level", "balanced")
reports, samples = [], []
model = None
for graph in graphs:
    name = graph["graph"]
    reference = gpu_reference = None
    records = {}
    for version in versions:
        log = (out / f"{name}.{version}.log").read_text()
        match = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
        if not match:
            raise ValueError(f"{name}/{version}: missing GPU identity")
        gpu = tuple(x.strip() for x in match.group(1).split(","))
        if len(gpu) != 3 or not all(gpu):
            raise ValueError(f"{name}/{version}: invalid GPU identity")
        if gpu_reference is not None and gpu != gpu_reference:
            raise ValueError(f"{name}/{version}: different GPU")
        gpu_reference = gpu
        if model is not None and (gpu[0], gpu[2]) != model:
            raise ValueError(f"{name}/{version}: different model or driver")
        model = (gpu[0], gpu[2])
        fingerprints = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if ([int(seed) for seed, _ in fingerprints] != list(range(1, 101))
                or len({f for _, f in fingerprints}) != 100
                or (reference is not None and fingerprints != reference)):
            raise ValueError(f"{name}/{version}: invalid permutations")
        reference = fingerprints
        timings = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        hosts = [float(t) for t in re.findall(r"^- BFS host time = ([\d.eE+-]+)ms$", log, re.M)]
        if (len(timings) != 100 or len(hosts) != 100 or
                not all(math.isfinite(x) and x > 0 for x in timings + hosts)):
            raise ValueError(f"{name}/{version}: invalid timings")
        if (len(re.findall(r"^- Error = 0$", log, re.M)) != 100 or
                not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
            raise ValueError(f"{name}/{version}: BFS validation failed")
        records[version] = (timings, hosts)
        for i, (kernel, host) in enumerate(zip(timings, hosts), 1):
            samples.append({"graph": name, "version": version, "seed": i,
                            "fingerprint": fingerprints[i-1][1], "kernel_ms": kernel, "host_ms": host})
    row = {key: graph[key] for key in ("graph", "family", "vertices", "edges", "reachable", "levels",
           "original_scan_idle", "adaptive_scan_idle", "original_edge_idle", "adaptive_edge_idle")}
    for version in versions:
        times, hosts = records[version]
        row[f"{version}_kernel_ms"] = statistics.mean(times)
        row[f"{version}_host_ms"] = statistics.mean(hosts)
        row[f"{version}_kernel_first5_ms"] = statistics.mean(times[:5])
        if version != "original":
            row[f"{version}_kernel_reduction_pct"] = (
                1 - statistics.mean(times) / statistics.mean(records["original"][0])) * 100
            row[f"{version}_host_reduction_pct"] = (
                1 - statistics.mean(hosts) / statistics.mean(records["original"][1])) * 100
    reports.append(row)

for filename, rows in (("graph-results.csv", reports), ("samples.csv", samples)):
    with (out / filename).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
print("| Vertices | Original kernel ms | Adaptive kernel ms | Adaptive time reduction | Balanced time reduction | Known level time reduction |")
print("| ---: | ---: | ---: | ---: | ---: | ---: |")
for size in sorted({int(row["vertices"]) for row in reports}):
    rows = [r for r in reports if int(r["vertices"]) == size]
    if len(rows) != 5:
        raise ValueError(f"{size}: expected five graph families")
    avg = lambda name: statistics.mean(r[name] for r in rows)
    print(f"| {size} | {avg('original_kernel_ms'):.6f} | {avg('adaptive_kernel_ms'):.6f} | "
          f"{avg('adaptive_kernel_reduction_pct'):+.2f}% | {avg('balanced_kernel_reduction_pct'):+.2f}% | "
          f"{avg('adaptive_level_kernel_reduction_pct'):+.2f}% |")
print("\n| Graph | Original kernel ms | Adaptive kernel ms | Adaptive reduction | Balanced reduction | Original host ms | Adaptive host ms |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for r in reports:
    print(f"| {r['graph']} | {r['original_kernel_ms']:.6f} | {r['adaptive_kernel_ms']:.6f} | "
          f"{r['adaptive_kernel_reduction_pct']:+.2f}% | {r['balanced_kernel_reduction_pct']:+.2f}% | "
          f"{r['original_host_ms']:.6f} | {r['adaptive_host_ms']:.6f} |")
print(f"\nGPU: {model[0]}, driver {model[1]}")
