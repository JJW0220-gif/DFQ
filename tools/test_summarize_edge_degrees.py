import tempfile
import unittest
from pathlib import Path

from summarize_edge_degrees import summarize


class EdgeDegreesTest(unittest.TestCase):
    def test_counts_threshold_and_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.txt"
            path.write_text("3 2051 1\n0 1\n1 2048\n2049 2\n")
            row = summarize(path)
            self.assertEqual(row["source_degree"], 2048)
            self.assertEqual(row["maximum_degree"], 2048)
            self.assertEqual(row["high_degree_vertices"], 1)
            self.assertEqual(row["high_degree_edges"], 2048)

    def test_rejects_bad_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "bad.txt"
            path.write_text("2 2 0\n0 1\n0 1\n")
            with self.assertRaises(ValueError):
                summarize(path)


if __name__ == "__main__":
    unittest.main()
