#!/usr/bin/env python3
import csv
import math
import re
import statistics
import sys
from pathlib import Path

DATASETS = ("amazon0302", "appu", "com-lj", "com-orkut", "graph500-scale18-ef16",
            "soc-catster", "web-BerkStan", "web-Google")


def main(out, graphs=("star-83968", "appu")):
    rows = []
    model_identity = None
    print("| Dataset | Original ms | Split ms | Split reduction | Adaptive ms | Adaptive + split ms | Split reduction vs adaptive |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for graph in graphs:
        reference = gpu_reference = None
        times = {}
        for version in ("original", "adaptive", "split_rotate", "adaptive_split_rotate"):
            log = (out / f"{graph}.{version}.log").read_text()
            match = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
            gpu = tuple(x.strip() for x in match.group(1).split(",")) if match else ()
            if len(gpu) != 3 or not all(gpu) or (gpu_reference is not None and gpu != gpu_reference):
                raise ValueError(f"{graph}/{version}: invalid or mismatched GPU")
            gpu_reference = gpu
            if model_identity is not None and model_identity != (gpu[0], gpu[2]):
                raise ValueError(f"{graph}/{version}: GPU model or driver mismatch")
            model_identity = (gpu[0], gpu[2])
            fingerprints = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
            if ([int(seed) for seed, _ in fingerprints] != list(range(1, 101)) or
                len({fingerprint for _, fingerprint in fingerprints}) != 100 or
                (reference is not None and fingerprints != reference)):
                raise ValueError(f"{graph}/{version}: invalid permutations")
            reference = fingerprints
            timings = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
            if (len(timings) != 100 or not all(math.isfinite(x) and x > 0 for x in timings) or
                len(re.findall(r"^- Error = 0$", log, re.M)) != 100 or
                not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
                raise ValueError(f"{graph}/{version}: invalid timings or BFS validation")
            times[version] = statistics.mean(timings)
            rows.extend(dict(graph=graph, version=version, seed=i + 1,
                             fingerprint=fingerprints[i][1], kernel_ms=t)
                        for i, t in enumerate(timings))
        a, b = times["original"], times["split_rotate"]
        c, d = times["adaptive"], times["adaptive_split_rotate"]
        print(f"| {graph} | {a:.6f} | {b:.6f} | {(1 - b / a) * 100:+.2f}% | "
              f"{c:.6f} | {d:.6f} | {(1 - d / c) * 100:+.2f}% |")
    with (out / "samples.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nGPU: {model_identity[0]}, driver {model_identity[1]}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--eight"):
        raise SystemExit("usage: summarize_edge_crosscheck.py RESULTS_DIRECTORY [--eight]")
    main(Path(sys.argv[1]), DATASETS if len(sys.argv) == 3 else ("star-83968", "appu"))
