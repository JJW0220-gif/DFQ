#!/usr/bin/env python3
import math
import re
import statistics
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize_steal.py RESULTS_DIRECTORY")
out = Path(sys.argv[1])
versions = (
    "base", "dfq_g_2048", "dfq_s_2048", "steal8", "steal32", "steal128",
    "steal512", "chunk8", "chunk16", "chunk32", "chunk64",
)
reference = None
print("| Version | Round 1 (ms) | Round 2 (ms) | Round 3 (ms) | Mean (ms) |")
print("| --- | ---: | ---: | ---: | ---: |")
for version in versions:
    means = []
    for round_number in range(1, 4):
        log = (out / f"{version}.{round_number}.log").read_text()
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if [int(seed) for seed, _ in permutations] != list(range(1, 101)):
            raise ValueError(f"{version}/{round_number}: incorrect seeds")
        fingerprints = [fingerprint for _, fingerprint in permutations]
        if len(set(fingerprints)) != 100:
            raise ValueError(f"{version}/{round_number}: duplicate fingerprints")
        if reference is not None and fingerprints != reference:
            raise ValueError(f"{version}/{round_number}: permutations differ from BASE")
        reference = fingerprints
        times = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        if len(times) != 100 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{version}/{round_number}: invalid timing records")
        if len(re.findall(r"^- Error = 0$", log, re.M)) != 100:
            raise ValueError(f"{version}/{round_number}: failed BFS validation")
        if not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M):
            raise ValueError(f"{version}/{round_number}: missing successful summary")
        means.append(statistics.mean(times))
    print(f"| {version} | " + " | ".join(f"{value:.6f}" for value in (*means, statistics.mean(means))) + " |")

log = (out / "steal32-stats.log").read_text()
stats = [tuple(map(int, values)) for values in re.findall(
    r"^- Steal stats = owned (\d+), remote (\d+)$", log, re.M
)]
permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
if ([int(seed) for seed, _ in permutations] != list(range(1, 101))
        or [fingerprint for _, fingerprint in permutations] != reference
        or len(stats) != 100 or any(own + remote != 14000 for own, remote in stats)
        or not any(remote for _, remote in stats)
        or len(re.findall(r"^- Error = 0$", log, re.M)) != 100
        or not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
    raise ValueError("invalid steal32 instrumentation results")
print(f"\nInstrumented remote frontiers: mean {statistics.mean(remote for _, remote in stats):.2f}/14000")
