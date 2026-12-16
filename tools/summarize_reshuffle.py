#!/usr/bin/env python3
import math
import re
import statistics
import sys
from pathlib import Path

versions = ("base", "dfq_g_2048", "dfq_s_2048")
datasets = (
    "amazon0302", "appu", "com-lj", "com-orkut",
    "graph500-scale18-ef16", "soc-catster", "web-BerkStan", "web-Google",
)

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize_reshuffle.py RESULTS_DIRECTORY")
out = Path(sys.argv[1])
print("| Dataset | BASE | DFQ-G-2048 | DFQ-S-2048 |")
print("| --- | ---: | ---: | ---: |")
for dataset in datasets:
    reference = None
    means = []
    for version in versions:
        log = (out / f"{version}.{dataset}.log").read_text()
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if [int(seed) for seed, _ in permutations] != list(range(1, 101)):
            raise ValueError(f"{version}/{dataset}: incorrect seeds")
        fingerprints = [fingerprint for _, fingerprint in permutations]
        if len(set(fingerprints)) != 100:
            raise ValueError(f"{version}/{dataset}: duplicate permutation fingerprint")
        if reference is not None and fingerprints != reference:
            raise ValueError(f"{version}/{dataset}: permutations differ from BASE")
        reference = fingerprints
        times = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        if len(times) != 100 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{version}/{dataset}: invalid time records")
        if len(re.findall(r"^- Error = 0$", log, re.M)) != 100:
            raise ValueError(f"{version}/{dataset}: failed BFS validation")
        if not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M):
            raise ValueError(f"{version}/{dataset}: missing successful summary")
        means.append(statistics.mean(times))
    print(f"| {dataset} | " + " | ".join(f"{mean:.6f}" for mean in means) + " |")
