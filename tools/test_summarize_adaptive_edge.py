import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from select_edge_sources import sources
from summarize_adaptive_edge import DATASETS, KINDS, PROFILES, VERSIONS

SCRIPT = Path(__file__).with_name("summarize_adaptive_edge.py").resolve()


class SourceSelectionTest(unittest.TestCase):
    def test_selects_median_and_reproducible_distinct_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.txt"
            path.write_text("6 7 5\n0 0\n0 2\n2 1\n3 1\n4 0\n4 3\n")
            rows = sources(path)
            self.assertEqual([(r["kind"], r["source"], r["degree"]) for r in rows[:2]],
                             [("maximum", 5, 3), ("median", 2, 1)])
            self.assertEqual(rows, sources(path))
            self.assertEqual(len({r["source"] for r in rows}), 5)

    def test_rejects_nonmaximum_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.txt"
            path.write_text("5 3 0\n0 0\n0 1\n1 2\n3 0\n3 0\n")
            with self.assertRaises(ValueError):
                sources(path)


class AdaptiveSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)

    def populate(self, mode):
        pairs = ([(x, "default") for x in DATASETS] if mode == "datasets" else
                 [(x, k) for x in ("graph500-scale18-ef16", "soc-catster") for k in KINDS])
        with (self.out / "sources.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=("dataset", "kind", "source", "degree"))
            writer.writeheader()
            for dataset, kind in pairs:
                writer.writerow(dict(dataset=dataset, kind=kind, source=0, degree=10000))
        for dataset, kind in pairs:
            graph = f"{dataset}.{kind}"
            active = VERSIONS + tuple(x + "_profile" for x in PROFILES) if mode == "sources" else VERSIONS
            for version in active:
                profile = version.endswith("_profile")
                n = 5 if profile else 100
                lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver", "Source  : 0"]
                for seed in range(1, n + 1):
                    lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}", "- Dist  = 0",
                                  "- Touch = 100 % (1 / 1)", "- Error = 0", "- Time  = 1ms"))
                    if profile:
                        counts = " ".join(["10000"] + ["0"] * 81)
                        split = 0 if version in ("original_profile", "adaptive_profile") else 1
                        lines.extend((f"- Profile level = 0, ns = 100, edges = {counts}",
                                      "- Frontier profile level = 0, vertices = 1, edges = 10000, "
                                      f"high_vertices = 1, high_edges = 10000, split = {split}"))
                lines.append(f"- Repeat = {n}, Avg Time = 1ms, Failed = 0")
                (self.out / f"{graph}.{version}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self, mode):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.out), mode],
                              capture_output=True, text=True)

    def test_eight_datasets_and_pairing(self):
        self.populate("datasets")
        result = self.run_summary("datasets")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "samples.csv").open(newline="") as file:
            self.assertEqual(sum(1 for _ in csv.DictReader(file)), 4800)
        path = self.out / "appu.default.adaptive_edge_level.log"
        path.write_text(path.read_text().replace("seed = 1, fingerprint = 1",
                                                "seed = 1, fingerprint = 999", 1))
        result = self.run_summary("datasets")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("permutation mismatch", result.stderr)

    def test_source_profiles_and_decision(self):
        self.populate("sources")
        result = self.run_summary("sources")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (self.out / "levels.csv").open(newline="") as file:
            self.assertEqual(sum(1 for _ in csv.DictReader(file)), 250)
        path = self.out / "soc-catster.median.adaptive_edge_level_profile.log"
        path.write_text(path.read_text().replace("high_edges = 10000, split = 1",
                                                "high_edges = 10000, split = 0", 1))
        result = self.run_summary("sources")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("wrong adaptive decision", result.stderr)


if __name__ == "__main__":
    unittest.main()
