#!/usr/bin/env python3
import csv
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

from summarize_three_factor import FIELDS, graph_info, parse_log, reduction

VERSIONS = ("base", "b", "f", "k", "bf", "bk", "fk", "bfk", "afk")
FAST_VERSIONS = {"f", "bf", "fk", "bfk", "afk"}
SIZES = (512, 4096, 14000, 32768, 83967, 83968, 83969, 100000, 160000, 262144)


def prepare(out):
    subprocess.run(
        [sys.executable, "tools/summarize_three_factor.py", "prepare", str(out)],
        check=True,
    )


def mean_time(rows, version):
    return statistics.mean(float(row[version]) for row in rows)


def geometric_reduction(rows, before, after):
    ratios = [float(row[before]) / float(row[after]) for row in rows]
    return (math.exp(statistics.mean(math.log(ratio) for ratio in ratios)) - 1) * 100


def aggregate_reduction(rows, before, after):
    return reduction(mean_time(rows, before), mean_time(rows, after))


def group_effects(rows, geometric=False):
    compare = geometric_reduction if geometric else aggregate_reduction
    return [
        compare(rows, "base", "b"),
        compare(rows, "base", "f"),
        compare(rows, "base", "k"),
        compare(rows, "fk", "bfk"),
        compare(rows, "bk", "bfk"),
        compare(rows, "bf", "bfk"),
        compare(rows, "afk", "bfk"),
    ]


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(out):
    with (out / "graphs.csv").open(newline="") as file:
        graphs = list(csv.DictReader(file))
    if len(graphs) != 58 or len({graph["graph"] for graph in graphs}) != 58:
        raise ValueError("expected 58 unique graphs")

    results, samples = [], []
    model = None
    for graph in graphs:
        name = graph["graph"]
        gpu_reference = fingerprint_reference = bfs_reference = None
        times = {}
        for version in VERSIONS:
            log = (out / f"{name}.{version}.log").read_text()
            gpu, fingerprints, timing, bfs = parse_log(log, name, version)
            if gpu_reference is not None and gpu != gpu_reference:
                raise ValueError(f"{name}/{version}: GPU mismatch within graph")
            current_model = (gpu[0], gpu[2])
            if model is not None and model != current_model:
                raise ValueError(f"{name}/{version}: GPU model or driver mismatch")
            gpu_reference, model = gpu, current_model
            if fingerprint_reference is not None and fingerprints != fingerprint_reference:
                raise ValueError(f"{name}/{version}: permutation mismatch")
            if bfs_reference is not None and bfs != bfs_reference:
                raise ValueError(f"{name}/{version}: BFS reachability mismatch")
            if (bfs[1][1] != graph["vertices"] or
                    not re.search(rf"^Source  :\s+{int(graph['source'])}$", log, re.M)):
                raise ValueError(f"{name}/{version}: graph or source mismatch")
            if version in FAST_VERSIONS:
                expected_path = "original" if int(graph["max_degree"]) < 2048 else "adaptive"
                if f"- Edge graph path = {expected_path}\n" not in log:
                    raise ValueError(f"{name}/{version}: incorrect fast path")

            fingerprint_reference, bfs_reference = fingerprints, bfs
            times[version] = statistics.mean(timing)
            samples.extend(
                dict(graph=name, group=graph["group"], vertices=graph["vertices"],
                     version=version, seed=index + 1,
                     fingerprint=fingerprints[index][1], kernel_ms=value)
                for index, value in enumerate(timing)
            )

        row = dict(graph)
        row.update(reachable=bfs[1][0], distance=bfs[0])
        row.update(times)
        row.update({f"{version}_pct": reduction(times["base"], times[version])
                    for version in VERSIONS[1:]})
        row.update({
            "b_alone_pct": reduction(times["base"], times["b"]),
            "f_alone_pct": reduction(times["base"], times["f"]),
            "k_alone_pct": reduction(times["base"], times["k"]),
            "b_on_fk_pct": reduction(times["fk"], times["bfk"]),
            "f_on_bk_pct": reduction(times["bk"], times["bfk"]),
            "k_on_bf_pct": reduction(times["bf"], times["bfk"]),
            "bfk_vs_afk_pct": reduction(times["afk"], times["bfk"]),
        })
        results.append(row)

    write_csv(out / "graph-results.csv", results)
    write_csv(out / "samples.csv", samples)

    synthetic = [row for row in results if row["group"] != "dataset"]
    datasets = [row for row in results if row["group"] == "dataset"]
    if len(synthetic) != 50 or len(datasets) != 8:
        raise ValueError("expected 50 synthetic graphs and eight benchmark datasets")

    print("# B/F/K ablation timing")
    print()
    print(f"GPU: {model[0]}, driver {model[1]}")
    print("Each version uses 100 matching shuffled seeds per graph; times are CUDA-event kernel ms.")
    print("All runs pass CPU BFS validation. Positive reductions mean faster runtime.")
    print()
    print("## Factor effects and B+F+K versus A+F+K")
    print()
    print("For 50 graphs, reductions use equal-graph arithmetic mean times; for eight datasets,")
    print("reductions are geometric means of per-dataset speed ratios.")
    print()
    headers = ("Graph set", "B alone", "F alone", "K alone", "B on F+K", "F on B+K",
               "K on B+F", "B+F+K vs A+F+K", "BFK faster")
    print("| " + " | ".join(headers) + " |")
    print("|" + " --- |" * len(headers))
    for label, rows, geometric in (
        ("50 synthetic", synthetic, False),
        ("8 datasets", datasets, True),
    ):
        effects = group_effects(rows, geometric)
        wins = sum(float(row["bfk"]) < float(row["afk"]) for row in rows)
        print("| " + " | ".join(
            [label, *(f"{value:+.2f}%" for value in effects),
             f"{wins}/{len(rows)}"]
        ) + " |")
    print()
    print("## Eight benchmark datasets")
    print()
    print("| Dataset | Base | B | F | K | B+F | B+K | F+K | B+F+K | A+F+K | BFK vs AFK |")
    print("| --- |" + " ---: |" * 10)
    for row in datasets:
        print("| " + " | ".join(
            [row["graph"], *(f"{float(row[version]):.6f}" for version in VERSIONS),
             f"{float(row['bfk_vs_afk_pct']):+.2f}%"]
        ) + " |")
    print()
    print("## Fifty synthetic graphs by vertex count")
    print()
    print("| Vertices | Base | B | F | K | B+F+K | A+F+K | BFK vs AFK |")
    print("| ---: |" + " ---: |" * 7)
    for size in SIZES:
        rows = [row for row in synthetic if int(row["vertices"]) == size]
        if len(rows) != 5:
            raise ValueError(f"expected five synthetic families at {size} vertices")
        values = [mean_time(rows, version) for version in
                  ("base", "b", "f", "k", "bfk", "afk")]
        delta = reduction(values[-1], values[-2])
        print("| " + " | ".join(
            [str(size), *(f"{value:.6f}" for value in values), f"{delta:+.2f}%"]
        ) + " |")
    print()
    print("## Per-dataset factor effects")
    print()
    print("| Dataset | B alone | F alone | K alone | B on F+K | F on B+K | K on B+F | BFK vs AFK |")
    print("| --- |" + " ---: |" * 7)
    for row in datasets:
        effects = group_effects([row])
        print("| " + " | ".join(
            [row["graph"], *(f"{value:+.2f}%" for value in effects)]
        ) + " |")


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] not in ("prepare", "summarize"):
        raise SystemExit("usage: summarize_bfk.py prepare|summarize RESULTS_DIRECTORY")
    output = Path(sys.argv[2])
    if sys.argv[1] == "prepare":
        prepare(output)
    else:
        summarize(output)
