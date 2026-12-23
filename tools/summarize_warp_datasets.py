#!/usr/bin/env python3
import math
import re
import statistics
import sys
from pathlib import Path

if len(sys.argv) not in (2, 3) or (len(sys.argv) == 3 and sys.argv[2] != "--all-scan-modes"):
    raise SystemExit("usage: summarize_warp_datasets.py RESULTS_DIRECTORY [--all-scan-modes]")
out = Path(sys.argv[1])
all_scan_modes = len(sys.argv) == 3
datasets = (
    "amazon0302", "com-lj", "com-orkut", "graph500-scale18-ef16",
    "soc-catster", "web-BerkStan", "web-Google",
)
versions = ("base", "dfq_g_2048", "dfq_s_2048", "warp_g", "warp_s")
if all_scan_modes:
    datasets = ("amazon0302", "appu") + datasets[1:]
    versions += ("balanced_g", "balanced_s")
if "warp scan index test passed" not in (out / "index-test.log").read_text():
    raise ValueError("missing successful index test")
if all_scan_modes and "balanced scan index test passed" not in (out / "index-test.log").read_text():
    raise ValueError("missing successful balanced scan index test")

rows = []
comparisons = []
expected_gpu = None
for dataset in datasets:
    reference = None
    reference_uuid = None
    times_by_version = {}
    for version in versions:
        log = (out / f"{version}.{dataset}.log").read_text()
        gpu = re.search(r"^name, uuid, driver_version\n([^\n]+)$", log, re.M)
        if not gpu:
            raise ValueError(f"{version}/{dataset}: missing GPU identity")
        gpu_fields = [field.strip() for field in gpu.group(1).split(",")]
        if len(gpu_fields) != 3 or not all(gpu_fields):
            raise ValueError(f"{version}/{dataset}: invalid GPU identity")
        current_gpu = (gpu_fields[0], gpu_fields[2])
        if expected_gpu is not None and current_gpu != expected_gpu:
            raise ValueError(f"{version}/{dataset}: GPU model or driver mismatch")
        expected_gpu = current_gpu
        if all_scan_modes and reference_uuid is not None and gpu_fields[1] != reference_uuid:
            raise ValueError(f"{version}/{dataset}: physical GPU mismatch")
        reference_uuid = gpu_fields[1]
        permutations = re.findall(r"^- Shuffle seed = (\d+), fingerprint = (\d+)$", log, re.M)
        if [int(seed) for seed, _ in permutations] != list(range(1, 101)):
            raise ValueError(f"{version}/{dataset}: incorrect seeds")
        fingerprints = [fingerprint for _, fingerprint in permutations]
        if len(set(fingerprints)) != 100 or (reference is not None and fingerprints != reference):
            raise ValueError(f"{version}/{dataset}: incorrect fingerprints")
        reference = fingerprints
        times = [float(t) for t in re.findall(r"^- Time  = ([\d.eE+-]+)ms$", log, re.M)]
        if len(times) != 100 or not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError(f"{version}/{dataset}: invalid time records")
        if len(re.findall(r"^- Error = 0$", log, re.M)) != 100:
            raise ValueError(f"{version}/{dataset}: failed BFS validation")
        if not re.search(r"^- Repeat = 100, Avg Time = [\d.eE+-]+ms, Failed = 0$", log, re.M):
            raise ValueError(f"{version}/{dataset}: missing successful summary")
        times_by_version[version] = times
    means = {version: statistics.mean(times) for version, times in times_by_version.items()}
    gain_g = (1 - means["warp_g"] / means["dfq_g_2048"]) * 100
    gain_s = (1 - means["warp_s"] / means["dfq_s_2048"]) * 100
    if all_scan_modes:
        rows.append(
            f"| {dataset} | {means['base']:.6f} | {means['dfq_g_2048']:.6f} | "
            f"{means['warp_g']:.6f} | {means['balanced_g']:.6f} | {means['dfq_s_2048']:.6f} | "
            f"{means['warp_s']:.6f} | {means['balanced_s']:.6f} |"
        )
    else:
        rows.append(
            f"| {dataset} | {means['base']:.6f} | {means['dfq_g_2048']:.6f} | "
            f"{means['warp_g']:.6f} | {gain_g:+.2f}% | {means['dfq_s_2048']:.6f} | "
            f"{means['warp_s']:.6f} | {gain_s:+.2f}% |"
        )
    wins_g = sum(a < b for a, b in zip(times_by_version["warp_g"], times_by_version["dfq_g_2048"]))
    wins_s = sum(a < b for a, b in zip(times_by_version["warp_s"], times_by_version["dfq_s_2048"]))
    if all_scan_modes:
        gain_bg = (1 - means["balanced_g"] / means["dfq_g_2048"]) * 100
        gain_bs = (1 - means["balanced_s"] / means["dfq_s_2048"]) * 100
        comparisons.append(
            f"| {dataset} | {gain_g:+.2f}% | {gain_bg:+.2f}% | "
            f"{gain_s:+.2f}% | {gain_bs:+.2f}% |"
        )
    else:
        comparisons.append(f"{dataset}: warp_g {wins_g}/100, warp_s {wins_s}/100")

if all_scan_modes:
    print("| Dataset | BASE | DFQ-G | Warp-G | Balanced-G | DFQ-S | Warp-S | Balanced-S |")
else:
    print("| Dataset | BASE | DFQ-G | Warp-G | G time reduction | DFQ-S | Warp-S | S time reduction |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
print("\n".join(rows))
print(f"\nGPU: {expected_gpu[0]}, driver {expected_gpu[1]}")
if all_scan_modes:
    print("\nTime reduction vs DFQ-G / DFQ-S:")
    print("| Dataset | Warp-G vs DFQ-G | Balanced-G vs DFQ-G | Warp-S vs DFQ-S | Balanced-S vs DFQ-S |")
    print("| --- | ---: | ---: | ---: | ---: |")
else:
    print("\nFaster paired samples (warp vs original):")
print("\n".join(comparisons))
