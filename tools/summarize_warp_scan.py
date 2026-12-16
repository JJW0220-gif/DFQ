#!/usr/bin/env python3
import math
import re
import statistics
import sys
from pathlib import Path

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize_warp_scan.py RESULTS_DIRECTORY")
out = Path(sys.argv[1])
versions = ("base", "dfq_g_2048", "dfq_s_2048", "warp_g", "warp_s")
balanced = (out / "balanced_g.1.log").exists() or (out / "balanced_s.1.log").exists()
if balanced:
    versions += ("balanced_g", "balanced_s")
reference = None
samples = {}
print("| Version | Round 1 | Round 2 | Round 3 | Round 4 | Round 5 | Mean (ms) |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
for version in versions:
    rounds = []
    for number in range(1, 6):
        log = (out / f"{version}.{number}.log").read_text()
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if [int(seed) for seed, _ in permutations] != list(range(1, 101)):
            raise ValueError(f"{version}/{number}: incorrect seeds")
        fingerprints = [fingerprint for _, fingerprint in permutations]
        if len(set(fingerprints)) != 100 or (reference is not None and fingerprints != reference):
            raise ValueError(f"{version}/{number}: incorrect fingerprints")
        reference = fingerprints
        times = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        if len(times) != 100 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{version}/{number}: invalid time records")
        if len(re.findall(r"^- Error = 0$", log, re.M)) != 100:
            raise ValueError(f"{version}/{number}: failed BFS validation")
        if not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M):
            raise ValueError(f"{version}/{number}: missing successful summary")
        rounds.append(times)
    samples[version] = rounds
    means = [statistics.mean(times) for times in rounds]
    print(f"| {version} | " + " | ".join(f"{value:.6f}" for value in (*means, statistics.mean(means))) + " |")

for dataset in ("amazon0302", "graph500-scale18-ef16", "com-orkut"):
    expected = None
    checks = ("warp_g", "warp_s") + (("balanced_g", "balanced_s") if balanced else ())
    for version in checks:
        log = (out / f"{version}.{dataset}.log").read_text()
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if [int(seed) for seed, _ in permutations] != [1, 2, 3]:
            raise ValueError(f"{version}/{dataset}: incorrect seeds")
        fingerprints = [fingerprint for _, fingerprint in permutations]
        if len(set(fingerprints)) != 3 or (expected is not None and fingerprints != expected):
            raise ValueError(f"{version}/{dataset}: incorrect fingerprints")
        expected = fingerprints
        if len(re.findall(r"^- Error = 0$", log, re.M)) != 3:
            raise ValueError(f"{version}/{dataset}: failed BFS validation")
        if not re.search(r"^- Repeat = 3, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M):
            raise ValueError(f"{version}/{dataset}: missing successful summary")
if "warp scan index test passed" not in (out / "index-test.log").read_text():
    raise ValueError("missing successful index test")
if balanced and "balanced scan index test passed" not in (out / "index-test.log").read_text():
    raise ValueError("missing successful balanced index test")

stat_versions = (("dfq_g_stats", 14), ("warp_g_stats", 82))
if balanced:
    stat_versions += (("balanced_g_stats", 82),)
for version, expected_active in stat_versions:
    log = (out / f"{version}.log").read_text()
    permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
    stats = [tuple(map(int, item)) for item in re.findall(
        r"^- Frontier CTA stats = level 2, active (\d+), min (\d+), max (\d+), total (\d+)$",
        log, re.M,
    )]
    if ([int(seed) for seed, _ in permutations] != list(range(1, 101))
            or [fingerprint for _, fingerprint in permutations] != reference
            or len(stats) != 100
            or any(active != expected_active or total != 12614 for active, low, high, total in stats)
            or len(re.findall(r"^- Error = 0$", log, re.M)) != 100
            or not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
        raise ValueError(f"{version}: invalid frontier instrumentation results")
    print(f"{version}: level-2 active CTAs {expected_active}, "
          f"average min/max frontier counts {statistics.mean(s[1] for s in stats):.2f}/"
          f"{statistics.mean(s[2] for s in stats):.2f}")

pairs = (("warp_g", "dfq_g_2048"), ("warp_s", "dfq_s_2048"),
         ("warp_g", "base"), ("warp_s", "base"))
if balanced:
    pairs += (("balanced_g", "dfq_g_2048"), ("balanced_s", "dfq_s_2048"),
              ("balanced_g", "warp_g"), ("balanced_s", "warp_s"),
              ("balanced_g", "base"), ("balanced_s", "base"))
for candidate, baseline in pairs:
    paired = [statistics.mean(samples[candidate][r][seed] - samples[baseline][r][seed]
                              for r in range(5)) for seed in range(100)]
    print(f"{candidate} vs {baseline}: faster for {sum(diff < 0 for diff in paired)}/100 "
          f"seed means; mean difference {statistics.mean(paired):.6f} ms")
