import csv
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("summarize_synthetic_scans.py").resolve()
VERSIONS = ("original", "adaptive", "adaptive_level", "balanced")


class SyntheticSummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        corpus = self.root / "results/load-imbalance-20261215"
        corpus.mkdir(parents=True)
        self.out = self.root / "output"
        self.out.mkdir()
        fields = ("graph", "family", "vertices", "edges", "reachable", "levels",
                  "original_scan_idle", "adaptive_scan_idle", "original_edge_idle",
                  "adaptive_edge_idle")
        with (corpus / "graph-summary.csv").open("w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=fields)
            writer.writeheader()
            for size in range(1, 11):
                for family in range(5):
                    name = f"graph-{size}-{family}"
                    writer.writerow(dict(zip(fields, (name, family, size, 1, 1, 1,
                                                       0, 0, 0, 0))))
                    for version in VERSIONS:
                        time = 2 if version == "original" else 1
                        lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver"]
                        for seed in range(1, 101):
                            lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}",
                                          "- Error = 0", f"- Time  = {time}ms",
                                          f"- BFS host time = {time}ms"))
                        lines.append(f"- Repeat = 100, Avg Time = {time}ms, Failed = 0")
                        (self.out / f"{name}.{version}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.out)],
                              cwd=self.root, capture_output=True, text=True)

    def test_valid_results(self):
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| graph-1-0 | 2.000000 | 1.000000 | +50.00%", result.stdout)
        with (self.out / "samples.csv").open(newline="") as file:
            self.assertEqual(sum(1 for _ in csv.DictReader(file)), 20000)

    def test_rejects_bad_logs(self):
        path = self.out / "graph-1-0.adaptive.log"
        original = path.read_text()
        cases = (
            ("GPU-test", "GPU-other", "different GPU"),
            ("seed = 1, fingerprint = 1", "seed = 1, fingerprint = 999", "invalid permutations"),
            ("- Error = 0", "- Error = 1", "BFS validation failed"),
            ("- BFS host time = 1ms\n", "", "invalid timings"),
        )
        for before, after, error in cases:
            with self.subTest(error=error):
                path.write_text(original.replace(before, after, 1))
                result = self.run_summary()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(error, result.stderr)
        path.write_text(original)


if __name__ == "__main__":
    unittest.main()
