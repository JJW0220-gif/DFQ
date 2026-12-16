import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from render_three_factor import render
from summarize_three_factor import FIELDS, VERSIONS, graph_info, parse_log, reduction, summarize


class ThreeFactorTest(unittest.TestCase):
    def test_graph_info_checks_degree_offsets(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "graph.txt"
            path.write_text("3 3 0\n0 2\n2 1\n3 0\n")
            self.assertEqual(graph_info("g", "test", path)["max_degree"], 2)
            path.write_text("3 3 0\n0 2\n1 1\n3 0\n")
            with self.assertRaises(ValueError):
                graph_info("g", "test", path)

    def test_log_rejects_bad_permutations_and_bfs_errors(self):
        log = ("name, uuid, driver_version\nGPU, uuid, driver\n"
               "- Shuffle seed = 1, fingerprint = 12\n- Dist  = 0\n"
               "- Touch = 100 % (1 / 1)\n- Error = 0\n- Time  = 1ms\n"
               "- Shuffle seed = 2, fingerprint = 13\n- Dist  = 0\n"
               "- Touch = 100 % (1 / 1)\n- Error = 0\n- Time  = 2ms\n"
               "- Repeat = 2, Avg Time = 1.5ms, Failed = 0\n")
        self.assertEqual(parse_log(log, "g", "base", n=2)[2], [1, 2])
        with self.assertRaises(ValueError):
            parse_log(log.replace("fingerprint = 13", "fingerprint = 12"), "g", "base", n=2)
        with self.assertRaises(ValueError):
            parse_log(log.replace("- Error = 0", "- Error = 1", 1), "g", "base", n=2)

    def test_conditional_reduction_uses_correct_baseline(self):
        self.assertAlmostEqual(reduction(4, 3), 25)
        self.assertAlmostEqual(reduction(3, 4), -100 / 3)

    def test_summary_checks_pairing_and_fast_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out / "graphs.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                for i in range(58):
                    writer.writerow(dict(graph=f"g{i}", group="dataset" if i < 8 else "test", input="g.txt",
                                         vertices=1, edges=0, source=0, max_degree=0))
            samples = "".join(
                f"- Shuffle seed = {i}, fingerprint = {i}\n- Dist  = 0\n"
                "- Touch = 100 % (1 / 1)\n- Error = 0\n- Time  = 1ms\n"
                for i in range(1, 101))
            for i in range(58):
                for version in VERSIONS:
                    fast = version in ("fast", "scan_fast", "fast_level", "all")
                    (out / f"g{i}.{version}.log").write_text(
                        "name, uuid, driver_version\nGPU, uuid, driver\nSource  : 0\n" +
                        ("- Edge graph path = original\n" if fast else "") + samples +
                        "- Repeat = 100, Avg Time = 1ms, Failed = 0\n")
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(out)
            with (out / "graph-results.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 58)
            self.assertEqual(float(rows[0]["scan_on_others_pct"]), 0)
            report = render(out, out)
            self.assertIn("| g0 | 1 | 1.000000", report)
            self.assertIn("| g0 | +0.00% / +0.00%", report)
            log = out / "g0.all.log"
            original = log.read_text()
            log.write_text(original.replace("fingerprint = 1\n", "fingerprint = 999\n", 1))
            with self.assertRaisesRegex(ValueError, "permutation mismatch"):
                with contextlib.redirect_stdout(io.StringIO()):
                    summarize(out)
            log.write_text(original.replace("path = original", "path = adaptive"))
            with self.assertRaisesRegex(ValueError, "incorrect fast path"):
                with contextlib.redirect_stdout(io.StringIO()):
                    summarize(out)


if __name__ == "__main__":
    unittest.main()
