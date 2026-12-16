#!/usr/bin/env python3
import csv
import math
import re
import statistics
import sys
from pathlib import Path

GRAPHS = ("uniform", "moderate", "hub")
VERSIONS = ("original", "split", "split_rotate", "original_profile", "split_profile", "split_rotate_profile")
FRONTIER = (1, 1024, 82943)
EDGES = (1024, 82943, 587777)


def mean(values):
    return statistics.mean(values)


def summarize(out):
    samples, levels, ctas = [], [], []
    model_identity = None
    for graph in GRAPHS:
        with (out / f"model-{graph}/measurements.csv").open(newline="") as file:
            measurements = list(csv.DictReader(file))
        if len(measurements) != 10 or any(
            (r["vertices"], r["edges"], r["reachable"], r["levels"]) !=
            ("83968", "671744", "83968", "3") for r in measurements
        ):
            raise ValueError(f"{graph}: graph controls do not match")
        with (out / f"model-{graph}/levels.csv").open(newline="") as file:
            model = {(int(r["permutation_seed"]), int(r["level"])): r
                     for r in csv.DictReader(file) if r["mode"] == "original"}
        if len(model) != 15 or any(
            (int(r["frontier_total"]), int(r["edge_total"])) != (FRONTIER[level], EDGES[level])
            for (_, level), r in model.items()
        ):
            raise ValueError(f"{graph}: frontier controls do not match")
        reference = gpu_reference = None
        for version in VERSIONS:
            log = (out / f"{graph}.{version}.log").read_text()
            match = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
            gpu = tuple(x.strip() for x in match.group(1).split(",")) if match else ()
            if len(gpu) != 3 or not all(gpu):
                raise ValueError(f"{graph}/{version}: invalid GPU identity")
            if gpu_reference is not None and gpu != gpu_reference:
                raise ValueError(f"{graph}/{version}: GPU mismatch")
            gpu_reference = gpu
            if model_identity is not None and (gpu[0], gpu[2]) != model_identity:
                raise ValueError(f"{graph}/{version}: GPU model or driver mismatch")
            model_identity = (gpu[0], gpu[2])
            n = 5 if version.endswith("_profile") else 100
            fingerprints = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
            if ([int(seed) for seed, _ in fingerprints] != list(range(1, n + 1)) or
                len({fingerprint for _, fingerprint in fingerprints}) != n):
                raise ValueError(f"{graph}/{version}: invalid permutations")
            if version == "original":
                reference = fingerprints
            elif fingerprints != reference[:n]:
                raise ValueError(f"{graph}/{version}: permutation mismatch")
            timings = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
            if len(timings) != n or not all(math.isfinite(x) and x > 0 for x in timings):
                raise ValueError(f"{graph}/{version}: invalid timings")
            if (len(re.findall(r"^- Error = 0$", log, re.M)) != n or
                not re.search(rf"^- Repeat = {n}, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
                raise ValueError(f"{graph}/{version}: BFS validation failed")
            for i, t in enumerate(timings):
                samples.append(dict(graph=graph, version=version, seed=i + 1,
                                    fingerprint=fingerprints[i][1], kernel_ms=t))
            profiles = re.findall(r"^- Profile level = (\d+), ns = (\d+), edges =((?: \d+)+)$",
                                  log, re.M)
            if len(profiles) != (n * 3 if version.endswith("_profile") else 0):
                raise ValueError(f"{graph}/{version}: invalid profile count")
            for i, (level_str, ns_str, values_str) in enumerate(profiles):
                seed, level = i // 3 + 1, int(level_str)
                values = [int(x) for x in values_str.split()]
                if level != i % 3 or len(values) != 82 or int(ns_str) <= 0 or sum(values) != EDGES[level]:
                    raise ValueError(f"{graph}/{version}: invalid level data")
                if version == "original_profile":
                    expected = model[seed, level]
                    if (max(values) != int(expected["edge_max"]) or
                        sum(v > 0 for v in values) != int(expected["edge_active"])):
                        raise ValueError(f"{graph}/{version}: GPU and CPU model disagree")
                maximum = max(values)
                levels.append(dict(graph=graph, version=version, seed=seed, level=level,
                                   frontier=FRONTIER[level], edges=sum(values),
                                   active_ctas=sum(v > 0 for v in values), max_edges=maximum,
                                   imbalance=1 - sum(values) / (82 * maximum),
                                   instrumented_level_ns=int(ns_str)))
                for block, count in enumerate(values):
                    ctas.append(dict(graph=graph, version=version, seed=seed, level=level,
                                     cta=block, edges=count))
    for name, rows in (("samples.csv", samples), ("levels.csv", levels), ("cta-edges.csv", ctas)):
        with (out / name).open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    print("| Graph | Original kernel ms | Split kernel ms | Split reduction | Rotated kernel ms | Rotated reduction |")
    print("| --- | ---: | ---: | ---: | ---: | ---: |")
    for graph in GRAPHS:
        a = mean(r["kernel_ms"] for r in samples if r["graph"] == graph and r["version"] == "original")
        b = mean(r["kernel_ms"] for r in samples if r["graph"] == graph and r["version"] == "split")
        c = mean(r["kernel_ms"] for r in samples if r["graph"] == graph and r["version"] == "split_rotate")
        print(f"| {graph} | {a:.6f} | {b:.6f} | {(1 - b / a) * 100:+.2f}% | "
              f"{c:.6f} | {(1 - c / a) * 100:+.2f}% |")
    print("\n| Graph | Version | Level | Frontier | Edges | Active CTAs | Max CTA edges | Imbalance | Instrumented level us |")
    print("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for graph in GRAPHS:
        for version in ("original_profile", "split_profile", "split_rotate_profile"):
            for level in range(3):
                rows = [r for r in levels if r["graph"] == graph and r["version"] == version and r["level"] == level]
                avg = lambda key: mean(r[key] for r in rows)
                print(f"| {graph} | {version} | {level} | {FRONTIER[level]} | {EDGES[level]} | "
                      f"{avg('active_ctas'):.1f} | {avg('max_edges'):.1f} | {avg('imbalance') * 100:.2f}% | "
                      f"{avg('instrumented_level_ns') / 1000:.2f} |")
    print(f"\nGPU: {model_identity[0]}, driver {model_identity[1]}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize_edge_skew.py RESULTS_DIRECTORY")
    summarize(Path(sys.argv[1]))
