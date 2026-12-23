import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("summarize_warp_datasets.py")
DATASETS = (
    "amazon0302", "com-lj", "com-orkut", "graph500-scale18-ef16",
    "soc-catster", "web-BerkStan", "web-Google",
)
TIMES = {"base": 3, "dfq_g_2048": 4, "dfq_s_2048": 2, "warp_g": 2, "warp_s": 4,
         "balanced_g": 1, "balanced_s": 3}


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        (self.out / "index-test.log").write_text(
            "warp scan index test passed\nbalanced scan index test passed\n")
        for dataset in ("appu",) + DATASETS:
            for version, time in TIMES.items():
                lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver"]
                for seed in range(1, 101):
                    lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}",
                                  "- Error = 0", f"- Time  = {time}ms"))
                lines.append(f"- Repeat = 100, Avg Time = {time}ms, Failed = 0")
                (self.out / f"{version}.{dataset}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.out), *args],
                              capture_output=True, text=True)

    def test_correct_speedup_and_regression(self):
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("+50.00%", result.stdout)
        self.assertIn("-100.00%", result.stdout)

    def test_all_scan_modes_reports_balanced_results(self):
        result = self.run_summary("--all-scan-modes")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("appu", result.stdout)
        self.assertIn("Balanced-G", result.stdout)
        self.assertIn("Time reduction vs DFQ-G / DFQ-S", result.stdout)
        self.assertIn("+75.00%", result.stdout)
        self.assertIn("-50.00%", result.stdout)

    def test_all_scan_modes_rejects_failed_balanced_bfs(self):
        path = self.out / "balanced_g.appu.log"
        path.write_text(path.read_text().replace("- Error = 0", "- Error = 1", 1))
        result = self.run_summary("--all-scan-modes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed BFS validation", result.stderr)

    def test_all_scan_modes_rejects_different_physical_gpu(self):
        path = self.out / "balanced_s.appu.log"
        path.write_text(path.read_text().replace("GPU-test", "GPU-other", 1))
        result = self.run_summary("--all-scan-modes")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("physical GPU mismatch", result.stderr)

    def test_rejects_mismatched_permutation(self):
        path = self.out / "warp_g.com-lj.log"
        path.write_text(path.read_text().replace("seed = 1, fingerprint = 1",
                                                "seed = 1, fingerprint = 999", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incorrect fingerprints", result.stderr)

    def test_rejects_failed_bfs(self):
        path = self.out / "warp_s.web-Google.log"
        path.write_text(path.read_text().replace("- Error = 0", "- Error = 1", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed BFS validation", result.stderr)

    def test_rejects_different_gpu_model(self):
        path = self.out / "base.com-orkut.log"
        path.write_text(path.read_text().replace("test GPU, GPU-test, driver",
                                                "other GPU, GPU-test, driver", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU model or driver mismatch", result.stderr)


if __name__ == "__main__":
    unittest.main()
