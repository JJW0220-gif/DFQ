#!/usr/bin/env python3
import math
import re
import statistics
import sys
from pathlib import Path

if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] not in ("--tile-sizes", "--queue-sizes", "--queue-intermediate", "--known-level", "--ablation")):
    raise SystemExit("usage: summarize_aggregate_s.py RESULTS_DIRECTORY [--tile-sizes|--queue-sizes|--queue-intermediate|--known-level|--ablation]")
out = Path(sys.argv[1])
versions = ("original_s", "aggregate_adaptive_s")
if len(sys.argv) == 3 and sys.argv[2] == "--tile-sizes":
    versions = ("original_s", "tile8_adaptive_s", "tile16_adaptive_s")
elif len(sys.argv) == 3 and sys.argv[2] == "--queue-sizes":
    versions = ("original_s", "queue4096_adaptive_s", "queue8192_adaptive_s")
elif len(sys.argv) == 3 and sys.argv[2] == "--queue-intermediate":
    versions = ("original_s", "queue3072_adaptive_s", "queue6144_adaptive_s")
elif len(sys.argv) == 3 and sys.argv[2] == "--known-level":
    versions = ("original_s", "queue4096_adaptive_s", "level4096_adaptive_s")
elif len(sys.argv) == 3:
    versions = ("original_s", "adaptive_s", "queue4096_s", "known_level_s",
                "adaptive_queue_s", "adaptive_level_s", "queue_level_s", "full_s")
datasets = (
    "amazon0302", "appu", "com-lj", "com-orkut",
    "graph500-scale18-ef16", "soc-catster", "web-BerkStan", "web-Google",
)
rows = []
ablation_rows = []
ablation_effects = []
expected_model = None
for dataset in datasets:
    reference = None
    reference_gpu = None
    samples = {}
    for version in versions:
        log = (out / f"{version}.{dataset}.log").read_text()
        gpu = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
        if not gpu:
            raise ValueError(f"{version}/{dataset}: missing GPU identity")
        gpu = tuple(field.strip() for field in gpu.group(1).split(","))
        if len(gpu) != 3 or not all(gpu):
            raise ValueError(f"{version}/{dataset}: invalid GPU identity")
        if reference_gpu is not None and gpu != reference_gpu:
            raise ValueError(f"{version}/{dataset}: GPU mismatch")
        reference_gpu = gpu
        model = (gpu[0], gpu[2])
        if expected_model is not None and expected_model != model:
            raise ValueError(f"{version}/{dataset}: GPU model or driver mismatch")
        expected_model = model
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        fingerprints = [value for _, value in permutations]
        if ([int(seed) for seed, _ in permutations] != list(range(1, 101))
                or len(set(fingerprints)) != 100
                or (reference is not None and fingerprints != reference)):
            raise ValueError(f"{version}/{dataset}: invalid permutations")
        reference = fingerprints
        times = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        if len(times) != 100 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{version}/{dataset}: invalid timings")
        if (len(re.findall(r"^- Error = 0$", log, re.M)) != 100
                or not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M)):
            raise ValueError(f"{version}/{dataset}: failed BFS validation")
        samples[version] = times
    original = statistics.mean(samples["original_s"])
    if len(sys.argv) == 3 and sys.argv[2] == "--ablation":
        means = {version: statistics.mean(times) for version, times in samples.items()}
        ablation_rows.append(f"| {dataset} | " + " | ".join(f"{means[v]:.6f}" for v in versions) + " |")
        # Compare each factor alone against baseline, and in the full combination
        # against the corresponding leave-one-out variant.
        pairs = (("adaptive_s", "original_s"), ("queue4096_s", "original_s"),
                 ("known_level_s", "original_s"), ("full_s", "queue_level_s"),
                 ("full_s", "adaptive_level_s"), ("full_s", "adaptive_queue_s"))
        effects = [(1 - means[with_factor] / means[without_factor]) * 100
                   for with_factor, without_factor in pairs]
        ablation_effects.append(f"| {dataset} | " + " | ".join(f"{value:+.2f}%" for value in effects) + " |")
        continue
    for version in versions[1:]:
        candidate = statistics.mean(samples[version])
        wins = sum(a < b for a, b in zip(samples[version], samples["original_s"]))
        rows.append(f"| {dataset} | {version} | {original:.6f} | {candidate:.6f} | "
                    f"{(1 - candidate / original) * 100:+.2f}% | {wins}/100 |")

if ablation_rows:
    print("| Dataset | Original | Adaptive | Queue | Level | Adaptive+Queue | Adaptive+Level | Queue+Level | Full |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print("\n".join(ablation_rows))
    print("\nTime reduction from each factor (alone / added last to full combination):")
    print("| Dataset | Adaptive alone | Queue alone | Level alone | Adaptive last | Queue last | Level last |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    print("\n".join(ablation_effects))
else:
    print("| Dataset | Candidate | Original S (ms) | Candidate (ms) | Time reduction | Faster seeds |")
    print("| --- | --- | ---: | ---: | ---: | ---: |")
    print("\n".join(rows))
print(f"\nGPU: {expected_model[0]}, driver {expected_model[1]}")
