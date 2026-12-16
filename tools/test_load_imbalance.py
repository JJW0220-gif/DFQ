import csv
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class LoadImbalanceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.exe = Path(cls.temp.name) / "load-imbalance"
        subprocess.run(["g++", "-O3", "-std=c++17", str(ROOT / "tools/load_imbalance.cpp"),
                        "-o", str(cls.exe)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def run_graph(self, content):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "graph.txt"
        path.write_text(content)
        out = Path(tmp.name) / "out"
        result = subprocess.run([self.exe, "--input", path, out], capture_output=True, text=True)
        return result, out

    def test_self_test(self):
        subprocess.run([self.exe, "--self-test"], check=True, capture_output=True)

    def test_source_disconnected_and_sink(self):
        # Source 1 reaches 0 and 2; 3 is unreachable. The last BFS layer has no edges.
        result, out = self.run_graph("4 2 1\n0 0\n0 2\n2 0\n2 0\n0 1\n2 1\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (out / "measurements.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 10)
        for row in rows:
            self.assertEqual((row["reachable"], row["levels"]), ("3", "2"))
            self.assertEqual((row["frontier_total"], row["edge_total"]), ("1", "2"))
            self.assertAlmostEqual(float(row["edge_idle"]), 81 / 82)
            self.assertEqual(row["wide_edge_idle"], "")
        with (out / "levels.csv").open(newline="") as file:
            levels = list(csv.DictReader(file))
        sink = [r for r in levels if r["level"] == "1"]
        self.assertTrue(all(r["edge_total"] == "0" and r["edge_idle"] == "" for r in sink))

    def test_empty_work_is_undefined(self):
        result, out = self.run_graph("2 0 0\n0 0\n0 0\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        with (out / "measurements.csv").open(newline="") as file:
            for row in csv.DictReader(file):
                self.assertEqual((row["frontier_idle"], row["edge_idle"], row["wide_edge_idle"]),
                                 ("", "", ""))

    def test_rejects_bad_csr(self):
        result, _ = self.run_graph("2 1 0\n0 1\n1 0\n3 1\n")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid CSR edge", result.stderr)


if __name__ == "__main__":
    unittest.main()
