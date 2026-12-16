import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from summarize_three_factor import DATASETS, FIELDS, VERSIONS
from summarize_three_factor_repeat import summarize


class RepeatSummaryTest(unittest.TestCase):
    def test_summary_rejects_mismatched_previous_permutation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out, previous = Path(tmp) / "new", Path(tmp) / "old"
            out.mkdir()
            previous.mkdir()
            graphs = [dict(graph=name, group="dataset", input=f"{name}.txt",
                           vertices="1", edges="0", source="0", max_degree="0") for name in DATASETS]
            with (out / "graphs.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS)
                writer.writeheader()
                writer.writerows(graphs)
            with (previous / "graph-results.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS + ("reachable", "distance"))
                writer.writeheader()
                writer.writerows(dict(g, reachable="1", distance="0") for g in graphs)
            with (previous / "samples.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=("graph", "version", "seed", "fingerprint"))
                writer.writeheader()
                writer.writerows(dict(graph=name, version=v, seed=i, fingerprint=i)
                                 for name in DATASETS for v in VERSIONS for i in range(1, 101))
            samples = "".join(f"- Shuffle seed = {i}, fingerprint = {i}\n- Dist  = 0\n"
                              "- Touch = 100 % (1 / 1)\n- Error = 0\n- Time  = 1ms\n"
                              for i in range(1, 101))
            for name in DATASETS:
                (previous / f"{name}.gpu.csv").write_text(
                    "name,uuid,driver_version\nGPU,uuid,driver\n")
                for version in VERSIONS:
                    fast = version in ("fast", "scan_fast", "fast_level", "all")
                    (out / f"{name}.{version}.log").write_text(
                        "name, uuid, driver_version\nGPU, uuid, driver\nSource  : 0\n" +
                        ("- Edge graph path = original\n" if fast else "") + samples +
                        "- Repeat = 100, Avg Time = 1ms, Failed = 0\n")
            with contextlib.redirect_stdout(io.StringIO()):
                summarize(out, previous)
            path = out / "appu.scan.log"
            path.write_text(path.read_text().replace("fingerprint = 1\n", "fingerprint = 999\n", 1))
            with self.assertRaisesRegex(ValueError, "permutation mismatch"):
                with contextlib.redirect_stdout(io.StringIO()):
                    summarize(out, previous)


if __name__ == "__main__":
    unittest.main()
