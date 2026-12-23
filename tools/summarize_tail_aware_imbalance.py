#!/usr/bin/env python3
import csv
import statistics
import sys
from pathlib import Path

from summarize_afk_imbalance import CTA_COUNT, STRIDE, imbalance, mean_present, parse_log, run_metrics, write_csv, percent

VARIANTS = ("base", "adaptive", "tail_aware", "afk", "tail_aware_afk")
BALANCED_VARIANTS = {"tail_aware", "tail_aware_afk"}
ADAPTIVE_VARIANTS = {"adaptive", "afk"}
COMPARISONS = (
    ("adaptive", "tail_aware", "A"),
    ("afk", "tail_aware_afk", "A+F+K"),
)


def scan_imbalance(vertices, variant):
    balanced = variant in BALANCED_VARIANTS or (
        variant in ADAPTIVE_VARIANTS and vertices <= STRIDE
    )
    loads = [0] * CTA_COUNT
    for vertex in range(vertices):
        if balanced:
            owner = ((vertex + 1) * CTA_COUNT - 1) // vertices
        else:
            owner = (vertex // 1024) % CTA_COUNT
        loads[owner] += 1
    return imbalance(loads)


def mean(values):
    return statistics.mean(values)


def summarize(out):
    with (out / "graphs.csv").open(newline="") as file:
        graphs = list(csv.DictReader(file))
    if len(graphs) != 50 or len({row["graph"] for row in graphs}) != 50:
        raise ValueError("expected 50 unique synthetic graphs")

    identities = {
        tuple(part.strip() for part in (out / f"{graph['graph']}.gpu.csv").read_text().strip().split(","))
        for graph in graphs
    }
    if any(len(parts) != 3 for parts in identities):
        raise ValueError("invalid GPU identity")
    hardware = {(parts[0], parts[2]) for parts in identities}
    if len(hardware) != 1:
        raise ValueError("GPU model or driver differs across graph runs")
    model, driver = hardware.pop()
    uuids = ", ".join(sorted(parts[1] for parts in identities))
    identity = f"{model}, driver {driver}; UUID(s): {uuids}"

    sample_rows = []
    level_rows = []
    cta_rows = []
    graph_rows = []
    per_graph = {}
    for graph in graphs:
        name = graph["graph"]
        parsed = {
            variant: parse_log(out / f"{name}.{variant}.log")
            for variant in VARIANTS
        }
        reference = parsed["base"]
        for variant in VARIANTS[1:]:
            for base, current in zip(reference, parsed[variant]):
                if (base["seed"], base["fingerprint"], base["distance"], base["touch"]) != (
                    current["seed"], current["fingerprint"],
                    current["distance"], current["touch"],
                ):
                    raise ValueError(f"{name}: inputs or BFS results differ for {variant}")

        per_graph[name] = {}
        for variant in VARIANTS:
            measured = []
            for run in parsed[variant]:
                metrics = run_metrics(run, variant in ADAPTIVE_VARIANTS)
                metrics["scan_imbalance"] = scan_imbalance(
                    int(graph["vertices"]), variant
                )
                measured.append(metrics)
                sample_rows.append({
                    "graph": name, "family": graph["family"],
                    "vertices": graph["vertices"], "variant": variant,
                    "seed": run["seed"], "fingerprint": run["fingerprint"],
                    "distance": run["distance"], "reachable": run["touch"][0],
                    "scan_imbalance": metrics["scan_imbalance"],
                    "edge_imbalance": metrics["edge_imbalance"],
                    "wide_edge_imbalance": metrics["wide_edge_imbalance"],
                    "split_levels": metrics["split_levels"],
                })
                for row in metrics["levels"]:
                    level_rows.append({
                        "graph": name, "family": graph["family"],
                        "vertices": graph["vertices"], "variant": variant,
                        "seed": run["seed"], **row,
                    })
                for row in metrics["cta"]:
                    cta_rows.append({
                        "graph": name, "variant": variant,
                        "seed": run["seed"], **row,
                    })
            per_graph[name][variant] = {
                "scan": mean(m["scan_imbalance"] for m in measured),
                "edge": mean_present(m["edge_imbalance"] for m in measured),
                "wide": mean_present(m["wide_edge_imbalance"] for m in measured),
                "split_runs": sum(m["split_levels"] > 0 for m in measured),
            }

        result = {
            "graph": name, "family": graph["family"],
            "vertices": graph["vertices"], "edges": graph["edges"],
        }
        for variant in VARIANTS:
            result[f"{variant}_scan"] = per_graph[name][variant]["scan"]
            result[f"{variant}_edge"] = per_graph[name][variant]["edge"]
            result[f"{variant}_wide_edge"] = per_graph[name][variant]["wide"]
        result["tail_scan_improvement_pp"] = 100 * (
            result["adaptive_scan"] - result["tail_aware_scan"]
        )
        result["tail_edge_improvement_pp"] = 100 * (
            result["adaptive_edge"] - result["tail_aware_edge"]
        )
        result["tail_afk_scan_improvement_pp"] = 100 * (
            result["afk_scan"] - result["tail_aware_afk_scan"]
        )
        result["tail_afk_edge_improvement_pp"] = 100 * (
            result["afk_edge"] - result["tail_aware_afk_edge"]
        )
        result["tail_aware_afk_split_runs"] = per_graph[name]["tail_aware_afk"]["split_runs"]
        graph_rows.append(result)

    size_rows = []
    for size in sorted({int(row["vertices"]) for row in graph_rows}):
        subset = [row for row in graph_rows if int(row["vertices"]) == size]
        result = {"vertices": size, "graphs": len(subset)}
        for variant in VARIANTS:
            for metric in ("scan", "edge", "wide_edge"):
                result[f"{variant}_{metric}"] = mean_present(
                    row[f"{variant}_{metric}"] for row in subset
                )
        for field in (
            "tail_scan_improvement_pp", "tail_edge_improvement_pp",
            "tail_afk_scan_improvement_pp", "tail_afk_edge_improvement_pp",
        ):
            result[field] = mean(row[field] for row in subset)
        size_rows.append(result)

    write_csv(out / "samples.csv", sample_rows, list(sample_rows[0]))
    write_csv(out / "levels.csv", level_rows, list(level_rows[0]))
    write_csv(out / "cta-edge-loads.csv", cta_rows, list(cta_rows[0]))
    write_csv(out / "graph-results.csv", graph_rows, list(graph_rows[0]))
    write_csv(out / "size-summary.csv", size_rows, list(size_rows[0]))

    overall = {
        variant: {
            metric: mean_present(row[f"{variant}_{metric}"] for row in graph_rows)
            for metric in ("scan", "edge", "wide_edge")
        }
        for variant in VARIANTS
    }
    comparisons = {}
    for old, new, label in COMPARISONS:
        scan_deltas = [
            row[f"{old}_scan"] - row[f"{new}_scan"] for row in graph_rows
        ]
        edge_deltas = [
            row[f"{old}_edge"] - row[f"{new}_edge"] for row in graph_rows
        ]
        comparisons[label] = {
            "scan": scan_deltas,
            "edge": edge_deltas,
            "scan_better": sum(delta > 1e-12 for delta in scan_deltas),
            "edge_better": sum(delta > 1e-12 for delta in edge_deltas),
            "edge_equal": sum(abs(delta) <= 1e-12 for delta in edge_deltas),
            "edge_worse": sum(delta < -1e-12 for delta in edge_deltas),
        }
    split_runs = sum(row["tail_aware_afk_split_runs"] for row in graph_rows)
    lines = [
        "# Tail-aware adaptive scanning: 50-graph GPU imbalance experiment",
        "",
        f"- GPU: {identity}",
        "- 50 synthetic graphs × 5 shuffle seeds × 5 variants; all BFS outputs matched the CPU reference.",
        "- Variants: Base, current A, Tail-aware A, current A+F+K, Tail-aware A+F+K.",
        "- GPU edge work is counted per CTA and BFS level using `DFQ_EDGE_PROFILE`.",
        "- Scan imbalance uses the exact CTA vertex-range mapping; K does not change work distribution.",
        "- Imbalance is a work-distribution score, not GPU idle time or runtime.",
        "",
        f"Current A scan imbalance: {percent(overall['adaptive']['scan'])}; "
        f"Tail-aware A: {percent(overall['tail_aware']['scan'])}.",
        f"Tail-aware A has lower scan imbalance on "
        f"{comparisons['A']['scan_better']}/50 graphs.",
        f"Current A edge imbalance: {percent(overall['adaptive']['edge'])}; "
        f"Tail-aware A: {percent(overall['tail_aware']['edge'])}.",
        f"Current A+F+K edge imbalance: {percent(overall['afk']['edge'])}; "
        f"Tail-aware A+F+K: {percent(overall['tail_aware_afk']['edge'])}.",
        f"Tail-aware A+F+K has lower scan imbalance on "
        f"{comparisons['A+F+K']['scan_better']}/50 graphs.",
        f"Tail-aware A+F+K had lower edge imbalance on "
        f"{comparisons['A+F+K']['edge_better']}/50 graphs, equal on "
        f"{comparisons['A+F+K']['edge_equal']}/50, and higher on "
        f"{comparisons['A+F+K']['edge_worse']}/50.",
        f"Tail-aware A+F+K executed edge splitting in {split_runs}/250 graph-seed runs.",
        "",
        "## By graph size",
        "",
        "| Vertices | A scan | Tail-aware scan | A edge | Tail-aware edge | A+F+K edge | Tail-aware A+F+K edge | A edge improvement | A+F+K edge improvement |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in size_rows:
        lines.append(
            f"| {row['vertices']} | {percent(row['adaptive_scan'])} | "
            f"{percent(row['tail_aware_scan'])} | {percent(row['adaptive_edge'])} | "
            f"{percent(row['tail_aware_edge'])} | {percent(row['afk_edge'])} | "
            f"{percent(row['tail_aware_afk_edge'])} | {row['tail_edge_improvement_pp']:+.2f} pp | "
            f"{row['tail_afk_edge_improvement_pp']:+.2f} pp |"
        )
    lines.extend([
        "",
        "Per-run, per-level, and per-CTA data: `samples.csv`, `levels.csv`, `cta-edge-loads.csv`. "
        "Per-graph and per-size summaries: `graph-results.csv`, `size-summary.csv`.",
        "",
        "Profiling atomics may affect scheduling; these counters measure assigned edge work, not "
        "runtime. The source retains its existing non-atomic `cost`/`done` race risk; CPU BFS "
        "validation does not rule out data races.",
    ])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"GPU: {identity}")
    print(
        f"Scan imbalance A {percent(overall['adaptive']['scan'])} -> "
        f"Tail-aware {percent(overall['tail_aware']['scan'])}"
    )
    print(
        f"AFK edge imbalance {percent(overall['afk']['edge'])} -> "
        f"Tail-aware AFK {percent(overall['tail_aware_afk']['edge'])}"
    )
    print(f"Report: {out / 'summary.md'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize_tail_aware_imbalance.py RESULTS_DIRECTORY")
    summarize(Path(sys.argv[1]))
