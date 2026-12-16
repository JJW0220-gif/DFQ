#!/usr/bin/env python3
import csv
import math
import re
import statistics
import sys
from pathlib import Path

VERSIONS = ("original", "adaptive", "split_rotate", "adaptive_split_rotate",
            "adaptive_edge_fast", "adaptive_edge_level")
PROFILES = ("original", "adaptive", "split_rotate", "adaptive_split_rotate", "adaptive_edge_level")
DATASETS = ("amazon0302", "appu", "com-lj", "com-orkut", "graph500-scale18-ef16",
            "soc-catster", "web-BerkStan", "web-Google")
KINDS = ("maximum", "median", "random1", "random2", "random3")


def summarize(out, mode):
    with (out / "sources.csv").open(newline="") as file:
        sources = list(csv.DictReader(file))
    expected = ([(name, "default") for name in DATASETS] if mode == "datasets" else
                [(name, kind) for name in ("graph500-scale18-ef16", "soc-catster") for kind in KINDS])
    if [(r["dataset"], r["kind"]) for r in sources] != expected:
        raise ValueError("invalid source list")
    samples, levels, ctas = [], [], []
    model_identity = None
    print("| Dataset/source | Original ms | Adaptive ms | Split ms | Adaptive + split ms | Fast ms | Level-adaptive ms | Level vs adaptive |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for source in sources:
        name = f"{source['dataset']}.{source['kind']}"
        reference = gpu_reference = None
        profile_reference = {}
        times = {}
        active_versions = VERSIONS + tuple(v + "_profile" for v in PROFILES) if mode == "sources" else VERSIONS
        for version in active_versions:
            log = (out / f"{name}.{version}.log").read_text()
            match = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
            gpu = tuple(x.strip() for x in match.group(1).split(",")) if match else ()
            if len(gpu) != 3 or not all(gpu) or (gpu_reference is not None and gpu != gpu_reference):
                raise ValueError(f"{name}/{version}: invalid or mismatched GPU")
            gpu_reference = gpu
            if model_identity is not None and model_identity != (gpu[0], gpu[2]):
                raise ValueError(f"{name}/{version}: GPU model or driver mismatch")
            model_identity = (gpu[0], gpu[2])
            if not re.search(rf"^Source  :\s+{int(source['source'])}$", log, re.M):
                raise ValueError(f"{name}/{version}: source mismatch")
            n = 5 if version.endswith("_profile") else 100
            fingerprints = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
            if ([int(seed) for seed, _ in fingerprints] != list(range(1, n + 1)) or
                len({fingerprint for _, fingerprint in fingerprints}) != n):
                raise ValueError(f"{name}/{version}: invalid permutations")
            if version == "original":
                reference = fingerprints
            elif fingerprints != reference[:n]:
                raise ValueError(f"{name}/{version}: permutation mismatch")
            timing = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
            distances = [int(x) for x in re.findall(r"^- Dist  = (\d+)$", log, re.M)]
            touches = [(int(a), int(b)) for a, b in re.findall(r"^- Touch = [\d.eE+-]+ % \((\d+) / (\d+)\)$", log, re.M)]
            if (len(timing) != n or len(distances) != n or len(touches) != n or
                not all(math.isfinite(x) and x > 0 for x in timing) or
                len(re.findall(r"^- Error = 0$", log, re.M)) != n or
                not re.search(rf"^- Repeat = {n}, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M) or
                len(set(distances)) != 1 or len(set(touches)) != 1):
                raise ValueError(f"{name}/{version}: invalid timing or BFS validation")
            if not version.endswith("_profile"):
                times[version] = statistics.mean(timing)
                samples.extend(dict(dataset=source["dataset"], kind=source["kind"], source=source["source"],
                                    version=version, seed=i + 1, fingerprint=fingerprints[i][1],
                                    kernel_ms=t, distance=distances[i], reachable=touches[i][0])
                               for i, t in enumerate(timing))
                continue
            cta_data = re.findall(r"^- Profile level = (\d+), ns = (\d+), edges =((?: \d+)+)$", log, re.M)
            frontier_data = re.findall(
                r"^- Frontier profile level = (\d+), vertices = (\d+), edges = (\d+), high_vertices = (\d+), high_edges = (\d+), split = ([01])$",
                log, re.M)
            count = distances[0] + 1
            if len(cta_data) != n * count or len(frontier_data) != n * count:
                raise ValueError(f"{name}/{version}: incomplete profile")
            for i, ((lev, ns, values), (lev2, frontier, edges, high, high_edges, split)) in enumerate(zip(cta_data, frontier_data)):
                seed, level = i // count + 1, int(lev)
                values = [int(x) for x in values.split()]
                frontier, edges, high, high_edges = map(int, (frontier, edges, high, high_edges))
                if (level != i % count or int(lev2) != level or len(values) != 82 or int(ns) <= 0 or
                    sum(values) != edges or high > frontier or high_edges > edges):
                    raise ValueError(f"{name}/{version}: invalid profile values")
                key = (seed, level)
                work = (frontier, edges, high, high_edges)
                if version == "original_profile":
                    profile_reference[key] = work
                elif profile_reference.get(key) != work:
                    raise ValueError(f"{name}/{version}: frontier profile mismatch")
                if version == "adaptive_edge_level_profile":
                    expected_split = high > 0 and high_edges > 8192 and high_edges * 100 > edges * 10
                    if int(split) != expected_split:
                        raise ValueError(f"{name}/{version}: wrong adaptive decision")
                maximum = max(values)
                levels.append(dict(dataset=source["dataset"], kind=source["kind"], source=source["source"],
                                   version=version, seed=seed, level=level, frontier=frontier, edges=edges,
                                   high_vertices=high, high_edges=high_edges, split=split,
                                   active_ctas=sum(v > 0 for v in values), max_cta_edges=maximum,
                                   edge_imbalance=(1 - edges / (82 * maximum)) if maximum else "",
                                   instrumented_level_ns=int(ns)))
                ctas.extend(dict(dataset=source["dataset"], kind=source["kind"], version=version,
                                 seed=seed, level=level, cta=block, edges=value)
                            for block, value in enumerate(values))
            for seed in range(1, n + 1):
                if sum(profile_reference[seed, level][0] for level in range(count)) != touches[seed - 1][0]:
                    raise ValueError(f"{name}/{version}: frontier count does not match reachable vertices")
        a = times["adaptive"]
        print(f"| {name} | " + " | ".join(f"{times[v]:.6f}" for v in VERSIONS) +
              f" | {(1 - times['adaptive_edge_level'] / a) * 100:+.2f}% |")
    for name, rows in (("samples.csv", samples), ("levels.csv", levels), ("cta-edges.csv", ctas)):
        if rows:
            with (out / name).open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    print(f"\nGPU: {model_identity[0]}, driver {model_identity[1]}")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[2] not in ("datasets", "sources"):
        raise SystemExit("usage: summarize_adaptive_edge.py RESULTS_DIRECTORY datasets|sources")
    summarize(Path(sys.argv[1]), sys.argv[2])
