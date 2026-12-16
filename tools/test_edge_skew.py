import csv
import subprocess
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path

import generate_edge_skew as graphs

SCRIPT = Path(__file__).with_name("summarize_edge_skew.py").resolve()
CROSSCHECK_SCRIPT = Path(__file__).with_name("summarize_edge_crosscheck.py").resolve()
VERSIONS = ("original", "split", "split_rotate", "original_profile", "split_profile", "split_rotate_profile")
LEVEL_EDGES = (1024, 82943, 587777)
LEVEL_FRONTIER = (1, 1024, 82943)


class GraphTest(unittest.TestCase):
    def test_graph_controls_and_reachability(self):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in ("uniform", "moderate", "hub"):
                path = Path(tmp) / f"{kind}.txt"
                graphs.write_graph(path, kind)
                with path.open() as file:
                    vertices, edges, source = map(int, next(file).split())
                    self.assertEqual((vertices, edges, source), (83968, 671744, 0))
                    offsets, degrees = [], []
                    for _ in range(vertices):
                        start, degree = map(int, next(file).split())
                        offsets.append(start)
                        degrees.append(degree)
                    neighbors = [int(line.split()[0]) for line in file]
                self.assertEqual(len(neighbors), edges)
                self.assertEqual(degrees, graphs.degrees(kind))
                self.assertEqual(offsets[0], 0)
                self.assertEqual(offsets[-1] + degrees[-1], edges)
                self.assertTrue(all(offsets[i] + degrees[i] == offsets[i + 1]
                                    for i in range(vertices - 1)))
                distance = [-1] * vertices
                distance[source] = 0
                queue = deque([source])
                while queue:
                    vertex = queue.popleft()
                    for i in range(offsets[vertex], offsets[vertex] + degrees[vertex]):
                        target = neighbors[i]
                        self.assertTrue(0 <= target < vertices)
                        if distance[target] == -1:
                            distance[target] = distance[vertex] + 1
                            queue.append(target)
                self.assertEqual([distance.count(i) for i in range(3)], list(LEVEL_FRONTIER))
                self.assertNotIn(-1, distance)
                self.assertEqual([sum(degrees[v] for v in range(vertices) if distance[v] == i)
                                  for i in range(3)], list(LEVEL_EDGES))
                with self.assertRaises(FileExistsError):
                    graphs.write_graph(path, kind)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        for graph in ("uniform", "moderate", "hub"):
            directory = self.out / f"model-{graph}"
            directory.mkdir()
            with (directory / "measurements.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=("vertices", "edges", "reachable", "levels"))
                writer.writeheader()
                for _ in range(10):
                    writer.writerow(dict(vertices=83968, edges=671744, reachable=83968, levels=3))
            with (directory / "levels.csv").open("w", newline="") as file:
                fields = ("mode", "permutation_seed", "level", "frontier_total",
                          "edge_total", "edge_max", "edge_active")
                writer = csv.DictWriter(file, fieldnames=fields)
                writer.writeheader()
                for seed in range(1, 6):
                    for level, total in enumerate(LEVEL_EDGES):
                        counts = graphs.distribute(total, 82)
                        writer.writerow(dict(mode="original", permutation_seed=seed, level=level,
                                             frontier_total=LEVEL_FRONTIER[level], edge_total=total,
                                             edge_max=max(counts), edge_active=sum(c > 0 for c in counts)))
            for version in VERSIONS:
                profile = version.endswith("_profile")
                count = 5 if profile else 100
                lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver"]
                for seed in range(1, count + 1):
                    lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}",
                                  "- Error = 0", "- Time  = 1ms"))
                    if profile:
                        for level, total in enumerate(LEVEL_EDGES):
                            counts = " ".join(map(str, graphs.distribute(total, 82)))
                            lines.append(f"- Profile level = {level}, ns = 100, edges = {counts}")
                lines.append(f"- Repeat = {count}, Avg Time = 1ms, Failed = 0")
                (self.out / f"{graph}.{version}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.out)],
                              capture_output=True, text=True)

    def test_valid_results(self):
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "cta-edges.csv").open(newline="") as file:
            self.assertEqual(sum(1 for _ in csv.DictReader(file)), 3 * 3 * 5 * 3 * 82)

    def test_rejects_mismatched_gpu_fingerprint_and_counts(self):
        path = self.out / "uniform.split_rotate_profile.log"
        original = path.read_text()
        for before, after, error in (
            ("GPU-test", "GPU-other", "GPU mismatch"),
            ("seed = 1, fingerprint = 1", "seed = 1, fingerprint = 999", "permutation mismatch"),
            ("ns = 100, edges = 13", "ns = 100, edges = 14", "invalid level data"),
            ("- Error = 0", "- Error = 1", "BFS validation failed"),
        ):
            with self.subTest(error=error):
                self.assertIn(before, original)
                path.write_text(original.replace(before, after, 1))
                result = self.run_summary()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)


class CrosscheckSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        datasets = ("star-83968", "amazon0302", "appu", "com-lj", "com-orkut",
                    "graph500-scale18-ef16", "soc-catster", "web-BerkStan", "web-Google")
        for graph in datasets:
            for version in ("original", "adaptive", "split_rotate", "adaptive_split_rotate"):
                lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver"]
                for seed in range(1, 101):
                    lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}",
                                  "- Error = 0", "- Time  = 1ms"))
                lines.append("- Repeat = 100, Avg Time = 1ms, Failed = 0")
                (self.out / f"{graph}.{version}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self, *args):
        return subprocess.run([sys.executable, str(CROSSCHECK_SCRIPT), str(self.out), *args],
                              capture_output=True, text=True)

    def test_paired_crosscheck(self):
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "samples.csv").open(newline="") as file:
            self.assertEqual(sum(1 for _ in csv.DictReader(file)), 800)

    def test_all_eight_datasets(self):
        result = self.run_summary("--eight")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "samples.csv").open(newline="") as file:
            samples = list(csv.DictReader(file))
        self.assertEqual(len(samples), 3200)
        self.assertEqual(len({sample["graph"] for sample in samples}), 8)

    def test_rejects_bad_crosscheck(self):
        path = self.out / "appu.adaptive_split_rotate.log"
        original = path.read_text()
        for before, after, error in (
            ("GPU-test", "GPU-other", "GPU"),
            ("seed = 1, fingerprint = 1", "seed = 1, fingerprint = 999", "invalid permutations"),
            ("- Error = 0", "- Error = 1", "BFS validation"),
        ):
            with self.subTest(error=error):
                path.write_text(original.replace(before, after, 1))
                result = self.run_summary()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)


if __name__ == "__main__":
    unittest.main()
