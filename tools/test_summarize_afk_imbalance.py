import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from summarize_afk_imbalance import CTA_COUNT, imbalance, parse_log, run_metrics


class AfkImbalanceTest(unittest.TestCase):
    def test_imbalance_handles_balanced_and_empty_loads(self):
        self.assertEqual(imbalance([3] * CTA_COUNT), 0)
        self.assertIsNone(imbalance([0] * CTA_COUNT))
        loads = [1] + [0] * (CTA_COUNT - 1)
        self.assertAlmostEqual(imbalance(loads), 81 / 82)

    def test_afk_metrics_use_split_scan_ranges_and_edge_profile(self):
        loads = [0] * CTA_COUNT
        loads[17] = 8
        run = {
            "touch": (82, 82),
            "cta": {0: loads},
            "frontier": {
                0: {
                    "vertices": 1,
                    "edges": 8,
                    "high_vertices": 0,
                    "high_edges": 0,
                    "split": 0,
                }
            },
        }
        metrics = run_metrics(run, adaptive_scan=True)
        self.assertEqual(metrics["scan_imbalance"], 0)
        self.assertAlmostEqual(metrics["edge_imbalance"], 81 / 82)
        self.assertEqual(metrics["wide_edge_imbalance"], "")

    def test_parse_log_requires_all_cta_edge_counts_and_bfs_pass(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "profile.log"
            loads = [0] * CTA_COUNT
            loads[17] = 8
            counts = " ".join(map(str, loads))
            path.write_text(
                "\n".join(
                    line
                    for seed in range(1, 6)
                    for line in (
                        f"- Shuffle seed = {seed}, fingerprint = {seed}",
                        "- Dist  = 1",
                        "- Touch = 100 % (2 / 2)",
                        "- Error = 0",
                        f"- Profile level = 0, ns = 10, edges = {counts}",
                        "- Frontier profile level = 0, vertices = 1, edges = 8, "
                        "high_vertices = 0, high_edges = 0, split = 0",
                    )
                )
            )
            self.assertEqual(len(parse_log(path)), 5)
            path.write_text(path.read_text().replace(counts, "0 8"))
            with self.assertRaisesRegex(ValueError, "invalid CTA profile"):
                parse_log(path)


if __name__ == "__main__":
    unittest.main()
