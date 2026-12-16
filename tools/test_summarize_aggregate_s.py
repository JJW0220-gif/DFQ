import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT = Path(__file__).with_name("summarize_aggregate_s.py")
DATASETS = (
    "amazon0302", "appu", "com-lj", "com-orkut", "graph500-scale18-ef16",
    "soc-catster", "web-BerkStan", "web-Google",
)
VERSIONS = (
    "original_s", "queue4096_adaptive_s", "level4096_adaptive_s",
    "adaptive_s", "queue4096_s", "known_level_s", "adaptive_queue_s",
    "adaptive_level_s", "queue_level_s", "full_s",
)


class SummaryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.out = Path(self.tmp.name)
        for dataset in DATASETS:
            for version in VERSIONS:
                time = 2 if version == "original_s" else 1
                lines = ["name, uuid, driver_version", "test GPU, GPU-test, driver"]
                for seed in range(1, 101):
                    lines.extend((f"- Shuffle seed = {seed}, fingerprint = {seed}",
                                  "- Error = 0", f"- Time  = {time}ms"))
                lines.append(f"- Repeat = 100, Avg Time = {time}ms, Failed = 0")
                (self.out / f"{version}.{dataset}.log").write_text("\n".join(lines) + "\n")

    def run_summary(self, mode="--known-level"):
        return subprocess.run([sys.executable, str(SCRIPT), str(self.out), mode],
                              capture_output=True, text=True)

    def test_paired_results(self):
        result = self.run_summary()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| appu | level4096_adaptive_s | 2.000000 | 1.000000 | +50.00% | 100/100 |",
                      result.stdout)

    def test_rejects_gpu_mismatch(self):
        path = self.out / "level4096_adaptive_s.appu.log"
        path.write_text(path.read_text().replace("GPU-test", "GPU-other", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("GPU mismatch", result.stderr)

    def test_rejects_mismatched_fingerprint(self):
        path = self.out / "level4096_adaptive_s.appu.log"
        path.write_text(path.read_text().replace("seed = 1, fingerprint = 1",
                                                "seed = 1, fingerprint = 999", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("invalid permutations", result.stderr)

    def test_rejects_failed_bfs(self):
        path = self.out / "level4096_adaptive_s.appu.log"
        path.write_text(path.read_text().replace("- Error = 0", "- Error = 1", 1))
        result = self.run_summary()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed BFS validation", result.stderr)

    def test_ablation_reports_single_and_leave_one_out_effects(self):
        result = self.run_summary("--ablation")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("| appu | +50.00% | +50.00% | +50.00% | +0.00% | +0.00% | +0.00% |",
                      result.stdout)

    def test_ablation_checks_every_variant(self):
        path = self.out / "adaptive_level_s.appu.log"
        path.write_text(path.read_text().replace("- Error = 0", "- Error = 1", 1))
        result = self.run_summary("--ablation")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("failed BFS validation", result.stderr)


if __name__ == "__main__":
    unittest.main()
