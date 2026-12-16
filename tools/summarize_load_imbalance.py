#!/usr/bin/env python3
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

if len(sys.argv) != 2:
    raise SystemExit("usage: summarize_load_imbalance.py RESULTS_DIRECTORY")
out = Path(sys.argv[1])
with (out / "measurements.csv").open(newline="") as file:
    rows = list(csv.DictReader(file))
sizes = (512, 4096, 14000, 32768, 83967, 83968, 83969, 100000, 160000, 262144)
families = ("random8", "local8", "community8", "hubs", "star")
data = {}
for row in rows:
    key = (row["graph"], int(row["permutation_seed"]), row["mode"])
    if key in data:
        raise ValueError(f"duplicate measurement: {key}")
    data[key] = row
for family in families:
    for size in sizes:
        name = f"{family}-{size}"
        for seed in range(1, 6):
            for mode in ("original", "adaptive"):
                row = data[name, seed, mode]
                if row["family"] != family or int(row["vertices"]) != size:
                    raise ValueError(f"invalid metadata: {name}")
                for metric in ("scan_idle", "frontier_idle", "edge_idle"):
                    if not 0 <= float(row[metric]) <= 1:
                        raise ValueError(f"invalid {metric}: {name}")
if len(data) != 50 * 5 * 2:
    raise ValueError("unexpected number of measurements")

graph_rows = []
for family in families:
    for size in sizes:
        name = f"{family}-{size}"
        group = [data[name, seed, mode] for seed in range(1, 6)
                 for mode in ("original", "adaptive")]
        first = group[0]
        result = {"graph": name, "family": family, "vertices": size,
                  "edges": first["edges"], "reachable": first["reachable"], "levels": first["levels"]}
        for mode in ("original", "adaptive"):
            subset = [r for r in group if r["mode"] == mode]
            for key in ("scan_active", "scan_idle", "frontier_idle", "edge_idle", "wide_edge_idle"):
                values = [float(r[key]) for r in subset if r[key] != ""]
                result[f"{mode}_{key}"] = statistics.mean(values) if values else ""
        graph_rows.append(result)

with (out / "graph-summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=graph_rows[0].keys())
    writer.writeheader()
    writer.writerows(graph_rows)

size_rows = []
for size in sizes:
    subset = [r for r in graph_rows if r["vertices"] == size]
    r = {"vertices": size}
    for mode in ("original", "adaptive"):
        for metric in ("scan_idle", "frontier_idle", "edge_idle", "wide_edge_idle"):
            vals = [row[f"{mode}_{metric}"] for row in subset if row[f"{mode}_{metric}"] != ""]
            r[f"{mode}_{metric}"] = statistics.mean(vals) if vals else ""
    size_rows.append(r)
with (out / "size-summary.csv").open("w", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=size_rows[0].keys())
    writer.writeheader()
    writer.writerows(size_rows)

print("| Vertices | Original scan | Adaptive scan | Original edges | Adaptive edges | Original wide edges | Adaptive wide edges |")
print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in size_rows:
    keys = ("original_scan_idle", "adaptive_scan_idle", "original_edge_idle",
            "adaptive_edge_idle", "original_wide_edge_idle", "adaptive_wide_edge_idle")
    values = [f"{100 * row[k]:.2f}%" if row[k] != "" else "N/A" for k in keys]
    print(f"| {row['vertices']} | " + " | ".join(values) + " |")
print("\n| Graph | Vertices | Edges | Reachable | Levels | Original scan | Adaptive scan | Original edges | Adaptive edges |")
print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
for row in graph_rows:
    print(f"| {row['graph']} | {row['vertices']} | {row['edges']} | {row['reachable']} | {row['levels']} | "
          f"{100 * row['original_scan_idle']:.2f}% | {100 * row['adaptive_scan_idle']:.2f}% | "
          f"{100 * row['original_edge_idle']:.2f}% | {100 * row['adaptive_edge_idle']:.2f}% |")

width, height = 1000, 480
left, right, top, bottom = 85, 955, 90, 375
parts = [
    f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title">',
    '<title id="title">Synthetic graphs: modeled CTA imbalance by graph size</title>',
    '<rect width="100%" height="100%" fill="white"/>',
    '<g font-family="sans-serif" fill="#263544">',
    '<text x="85" y="34" font-size="21" font-weight="bold">Synthetic graphs: modeled CTA imbalance</text>',
    '<text x="85" y="57" font-size="13">Mean of five graph families × five permutations; lower is more balanced</text>',
]
for tick in range(0, 101, 20):
    y = bottom - tick / 100 * (bottom - top)
    parts.append(f'<path d="M {left} {y} H {right}" stroke="#dce4ec"/>')
    parts.append(f'<text x="{left-10}" y="{y+4}" text-anchor="end" font-size="12">{tick}%</text>')
xs = [left + i * (right - left) / (len(sizes) - 1) for i in range(len(sizes))]
for x, size in zip(xs, sizes):
    parts.append(f'<text x="{x:.2f}" y="{bottom+21}" text-anchor="middle" font-size="11">{size}</text>')
series = (
    ("original_scan_idle", "#2869aa", "Original scan", ""),
    ("adaptive_scan_idle", "#e88627", "Adaptive scan", ""),
    ("original_edge_idle", "#2869aa", "Original frontier edges", "5 4"),
    ("adaptive_edge_idle", "#e88627", "Adaptive frontier edges", "5 4"),
)
for i, (key, color, label, dash) in enumerate(series):
    pts = " ".join(f"{x:.2f},{bottom - r[key]*(bottom-top):.2f}" for x, r in zip(xs, size_rows))
    dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
    parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="2.5"{dash_attr}/>')
    for x, row in zip(xs, size_rows):
        y = bottom - row[key] * (bottom - top)
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
    lx = 85 + (i % 2) * 295
    ly = 419 + (i // 2) * 23
    parts.append(f'<path d="M {lx} {ly} h 32" stroke="{color}" stroke-width="3"{dash_attr}/>')
    parts.append(f'<text x="{lx+40}" y="{ly+4}" font-size="13">{escape(label)}</text>')
parts.append('<text x="955" y="465" text-anchor="end" font-size="12">X: vertex count (categorical) · 83,968 is the adaptive threshold</text>')
parts.append('</g></svg>')
(out / "imbalance-by-size.svg").write_text("\n".join(parts) + "\n")
