#!/usr/bin/env python3
import csv
import re
import statistics
import sys
from pathlib import Path

CTA_COUNT = 82
REPEATS = 5
STRIDE = CTA_COUNT * 1024


def imbalance(loads):
    total = sum(loads)
    maximum = max(loads, default=0)
    return None if maximum == 0 else 1.0 - total / (CTA_COUNT * maximum)


def parse_log(path):
    runs = []
    current = None

    def finish():
        if current is None:
            return
        if current["errors"] != 1:
            raise ValueError(f"{path}: seed {current['seed']} did not pass BFS validation")
        levels = sorted(current["cta"])
        if levels != list(range(len(levels))) or levels != sorted(current["frontier"]):
            raise ValueError(f"{path}: incomplete profile levels for seed {current['seed']}")
        for level in levels:
            if sum(current["cta"][level]) != current["frontier"][level]["edges"]:
                raise ValueError(f"{path}: CTA edge counts do not match frontier edges")
        runs.append(current.copy())

    for line in path.read_text().splitlines():
        match = re.fullmatch(r"- Shuffle seed = (\d+), fingerprint = (\d+)", line)
        if match:
            finish()
            current = {
                "seed": int(match.group(1)),
                "fingerprint": match.group(2),
                "errors": 0,
                "distance": None,
                "touch": None,
                "cta": {},
                "frontier": {},
            }
            continue
        if current is None:
            continue
        if re.fullmatch(r"- Error = 0", line):
            current["errors"] += 1
            continue
        match = re.fullmatch(r"- Dist  = (\d+)", line)
        if match:
            current["distance"] = int(match.group(1))
            continue
        match = re.fullmatch(r"- Touch = .* \((\d+) / (\d+)\)", line)
        if match:
            current["touch"] = (int(match.group(1)), int(match.group(2)))
            continue
        match = re.fullmatch(r"- Profile level = (\d+), ns = \d+, edges =(.*)", line)
        if match:
            level = int(match.group(1))
            loads = [int(value) for value in match.group(2).split()]
            if len(loads) != CTA_COUNT or level in current["cta"]:
                raise ValueError(f"{path}: invalid CTA profile at level {level}")
            current["cta"][level] = loads
            continue
        match = re.fullmatch(
            r"- Frontier profile level = (\d+), vertices = (\d+), edges = (\d+), "
            r"high_vertices = (\d+), high_edges = (\d+), split = ([01])",
            line,
        )
        if match:
            level = int(match.group(1))
            if level in current["frontier"]:
                raise ValueError(f"{path}: duplicate frontier profile at level {level}")
            current["frontier"][level] = {
                "vertices": int(match.group(2)),
                "edges": int(match.group(3)),
                "high_vertices": int(match.group(4)),
                "high_edges": int(match.group(5)),
                "split": int(match.group(6)),
            }
    finish()
    if len(runs) != REPEATS or [run["seed"] for run in runs] != list(range(1, REPEATS + 1)):
        raise ValueError(f"{path}: expected shuffle seeds 1-{REPEATS}")
    if any(run["distance"] is None or run["touch"] is None for run in runs):
        raise ValueError(f"{path}: missing BFS result")
    return runs


def run_metrics(run, adaptive_scan):
    total_edges = 0
    sum_level_max = 0
    wide_total = 0
    wide_max = 0
    split_levels = 0
    level_rows = []
    cta_rows = []
    for level in sorted(run["cta"]):
        loads = run["cta"][level]
        info = run["frontier"][level]
        active = sum(load > 0 for load in loads)
        maximum = max(loads)
        score = imbalance(loads)
        total_edges += sum(loads)
        sum_level_max += maximum
        if info["vertices"] >= CTA_COUNT and maximum:
            wide_total += sum(loads)
            wide_max += maximum
        split_levels += info["split"]
        level_rows.append({
            "level": level,
            "frontier_vertices": info["vertices"],
            "frontier_edges": info["edges"],
            "high_vertices": info["high_vertices"],
            "high_edges": info["high_edges"],
            "split": info["split"],
            "edge_total": sum(loads),
            "active_ctas": active,
            "max_edges_per_cta": maximum,
            "edge_imbalance": "" if score is None else score,
        })
        cta_rows.extend(
            {"level": level, "cta": cta, "edges": load}
            for cta, load in enumerate(loads)
        )

    owner_counts = [0] * CTA_COUNT
    n = run["touch"][1]
    for vertex in range(n):
        if adaptive_scan and n <= STRIDE:
            owner = ((vertex + 1) * CTA_COUNT - 1) // n
        else:
            owner = (vertex // 1024) % CTA_COUNT
        owner_counts[owner] += 1

    return {
        "scan_imbalance": imbalance(owner_counts),
        "edge_imbalance": "" if sum_level_max == 0
        else 1.0 - total_edges / (CTA_COUNT * sum_level_max),
        "wide_edge_imbalance": "" if wide_max == 0
        else 1.0 - wide_total / (CTA_COUNT * wide_max),
        "split_levels": split_levels,
        "levels": level_rows,
        "cta": cta_rows,
    }


def mean_present(values):
    present = [float(value) for value in values if value != ""]
    return statistics.mean(present) if present else ""


def write_csv(path, rows, fields):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percent(value):
    return "N/A" if value == "" else f"{100 * value:.2f}%"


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
    better = 0
    split_runs = 0
    for graph in graphs:
        name = graph["graph"]
        parsed = {
            variant: parse_log(out / f"{name}.{variant}.log")
            for variant in ("base", "afk")
        }
        for base, afk in zip(parsed["base"], parsed["afk"]):
            if (base["seed"], base["fingerprint"], base["distance"], base["touch"]) != (
                afk["seed"], afk["fingerprint"], afk["distance"], afk["touch"]
            ):
                raise ValueError(f"{name}: baseline and A+F+K BFS inputs/results differ")
        measured = {}
        for variant, runs in parsed.items():
            measured[variant] = []
            for run in runs:
                metrics = run_metrics(run, variant == "afk")
                measured[variant].append(metrics)
                split_runs += metrics["split_levels"] > 0 if variant == "afk" else 0
                sample_rows.append({
                    "graph": name,
                    "family": graph["family"],
                    "vertices": graph["vertices"],
                    "variant": variant,
                    "seed": run["seed"],
                    "fingerprint": run["fingerprint"],
                    "distance": run["distance"],
                    "reachable": run["touch"][0],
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
        base_mean = mean_present(m["edge_imbalance"] for m in measured["base"])
        afk_mean = mean_present(m["edge_imbalance"] for m in measured["afk"])
        base_wide = mean_present(m["wide_edge_imbalance"] for m in measured["base"])
        afk_wide = mean_present(m["wide_edge_imbalance"] for m in measured["afk"])
        base_scan = mean_present(m["scan_imbalance"] for m in measured["base"])
        afk_scan = mean_present(m["scan_imbalance"] for m in measured["afk"])
        better += afk_mean < base_mean
        graph_rows.append({
            "graph": name, "family": graph["family"], "vertices": graph["vertices"],
            "edges": graph["edges"],
            "base_scan_imbalance": base_scan, "afk_scan_imbalance": afk_scan,
            "base_edge_imbalance": base_mean, "afk_edge_imbalance": afk_mean,
            "edge_imbalance_reduction_pp": 100 * (base_mean - afk_mean),
            "base_wide_edge_imbalance": base_wide, "afk_wide_edge_imbalance": afk_wide,
            "wide_edge_imbalance_reduction_pp":
                "" if base_wide == "" or afk_wide == "" else 100 * (base_wide - afk_wide),
            "afk_split_runs": sum(m["split_levels"] > 0 for m in measured["afk"]),
        })

    size_rows = []
    for size in sorted({int(row["vertices"]) for row in graph_rows}):
        subset = [row for row in graph_rows if int(row["vertices"]) == size]
        size_rows.append({
            "vertices": size,
            "graphs": len(subset),
            "base_scan_imbalance": mean_present(row["base_scan_imbalance"] for row in subset),
            "afk_scan_imbalance": mean_present(row["afk_scan_imbalance"] for row in subset),
            "base_edge_imbalance": mean_present(row["base_edge_imbalance"] for row in subset),
            "afk_edge_imbalance": mean_present(row["afk_edge_imbalance"] for row in subset),
            "edge_imbalance_reduction_pp": mean_present(
                row["edge_imbalance_reduction_pp"] / 100 for row in subset
            ) * 100,
            "base_wide_edge_imbalance": mean_present(row["base_wide_edge_imbalance"] for row in subset),
            "afk_wide_edge_imbalance": mean_present(row["afk_wide_edge_imbalance"] for row in subset),
            "wide_edge_imbalance_reduction_pp": mean_present(
                float(row["wide_edge_imbalance_reduction_pp"]) / 100
                for row in subset if row["wide_edge_imbalance_reduction_pp"] != ""
            ) * 100 if any(row["wide_edge_imbalance_reduction_pp"] != "" for row in subset) else "",
        })

    fields = list(graph_rows[0])
    write_csv(out / "graph-results.csv", graph_rows, fields)
    write_csv(out / "size-summary.csv", size_rows, list(size_rows[0]))
    write_csv(out / "samples.csv", sample_rows, list(sample_rows[0]))
    write_csv(out / "levels.csv", level_rows, list(level_rows[0]))
    write_csv(out / "cta-edge-loads.csv", cta_rows, list(cta_rows[0]))

    overall_base = mean_present(row["base_edge_imbalance"] for row in graph_rows)
    overall_afk = mean_present(row["afk_edge_imbalance"] for row in graph_rows)
    overall_wide_base = mean_present(row["base_wide_edge_imbalance"] for row in graph_rows)
    overall_wide_afk = mean_present(row["afk_wide_edge_imbalance"] for row in graph_rows)
    lines = [
        "# A+F+K GPU CTA edge-load imbalance: 50 synthetic graphs",
        "",
        f"- GPU: {identity}",
        "- 50 graphs × 5 identical shuffle seeds, each checked against CPU BFS.",
        "- Base and A+F+K use the same graph, seed, GPU, and source.",
        "- Edge loads are actual per-CTA neighbor-edge counters from the instrumented GPU kernel.",
        "- `1 - total_edges / (82 × sum(level_max_edges_per_CTA))`; lower is more balanced.",
        "- This is a work-distribution metric, not measured GPU idle time or runtime.",
        "- Scan imbalance is calculated exactly from the kernel's CTA index ranges; K does not change work assignment.",
        "",
        f"Across 50 equally weighted graphs, edge imbalance was {percent(overall_base)} for Base "
        f"and {percent(overall_afk)} for A+F+K "
        f"({100 * (overall_base - overall_afk):+.2f} percentage points; "
        f"A+F+K lower on {better}/50 graphs).",
        f"Wide-layer edge imbalance (frontier vertices ≥ 82) was {percent(overall_wide_base)} "
        f"for Base and {percent(overall_wide_afk)} for A+F+K.",
        f"F split high-degree frontier work in {split_runs}/250 A+F+K graph-shuffle runs.",
        "",
        "## By graph size",
        "",
        "| Vertices | Base scan | A+F+K scan | Base edge | A+F+K edge | Edge improvement | Base wide edge | A+F+K wide edge | Wide improvement |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in size_rows:
        wide_improvement = (
            f"{row['wide_edge_imbalance_reduction_pp']:+.2f} pp"
            if row["wide_edge_imbalance_reduction_pp"] != ""
            else "N/A"
        )
        lines.append(
            f"| {row['vertices']} | {percent(row['base_scan_imbalance'])} | "
            f"{percent(row['afk_scan_imbalance'])} | {percent(row['base_edge_imbalance'])} | "
            f"{percent(row['afk_edge_imbalance'])} | {row['edge_imbalance_reduction_pp']:+.2f} pp | "
            f"{percent(row['base_wide_edge_imbalance'])} | {percent(row['afk_wide_edge_imbalance'])} | "
            f"{wide_improvement} |"
        )
    lines.extend([
        "",
        "Raw per-run, per-level, and per-CTA data are in `samples.csv`, `levels.csv`, "
        "`cta-edge-loads.csv`; per-graph and per-size summaries are in `graph-results.csv` "
        "and `size-summary.csv`.",
        "",
        "Instrumentation adds global atomics and may affect scheduling; interpret the edge counters "
        "as assigned edge work, not a timing or utilization measurement. The BFS source retains its "
        "existing non-atomic `cost`/`done` race risk; all runs passed CPU BFS validation, which does "
        "not rule out data races.",
    ])
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print(f"GPU: {identity}")
    print(f"Edge imbalance: Base {percent(overall_base)}, A+F+K {percent(overall_afk)}")
    print(f"A+F+K lower on {better}/50 graphs; report: {out / 'summary.md'}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: summarize_afk_imbalance.py RESULTS_DIRECTORY")
    summarize(Path(sys.argv[1]))
