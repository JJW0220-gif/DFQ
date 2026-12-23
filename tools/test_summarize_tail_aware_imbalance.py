import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

from summarize_tail_aware_imbalance import scan_imbalance
from summarize_afk_imbalance import STRIDE


class TailAwareScanTest(unittest.TestCase):
    def test_balanced_partition_removes_large_graph_tail_batch_imbalance(self):
        current = scan_imbalance(100000, "adaptive")
        tail_aware = scan_imbalance(100000, "tail_aware")
        self.assertAlmostEqual(current, 0.40453506097560976)
        self.assertAlmostEqual(tail_aware, 1 - 100000 / (82 * 1220))
        self.assertLess(tail_aware, 0.0004)

    def test_tail_aware_preserves_small_graph_partition_and_activates_all_ctas(self):
        for vertices in (512, 4096, 14000, STRIDE):
            self.assertEqual(
                scan_imbalance(vertices, "tail_aware"),
                scan_imbalance(vertices, "adaptive"),
            )
        self.assertEqual(scan_imbalance(100000, "tail_aware"), scan_imbalance(100000, "tail_aware_afk"))


if __name__ == "__main__":
    unittest.main()
