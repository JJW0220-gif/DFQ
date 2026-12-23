import contextlib
import csv
import io
import tempfile
import unittest
from pathlib import Path

from summarize_bfk import VERSIONS, reduction, summarize
from summarize_three_factor import FIELDS


class BFKSummaryTest(unittest.TestCase):
    def test_reduction_sign(self):
        self.assertAlmostEqual(reduction(4, 3), 25)
        self.assertAlmostEqual(reduction(3, 4), -100 / 3)

    def test_summary_validates_and_compares_all_graphs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out / "graphs.csv").open("w", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=FIELDS, lineterminator="\n")
                writer.writeheader()
                for index in range(8):
                    writer.writerow(dict(graph=f"dataset{index}", group="dataset",
                                         input="g.txt", vertices=1, edges=0,
                                         source=0, max_degree=0))
                for size in (512, 4096, 14000, 32768, 83967,
                             83968, 83969, 100000, 160000, 262144):
                    for family in range(5):
                        writer.writerow(dict(graph=f"g{size}-{family}", group="synthetic",
                                             input="g.txt", vertices=size, edges=0,
                                             source=0, max_degree=0))

            times = dict(base=1.0, b=0.9, f=0.8, k=0.95, bf=0.7,
                         bk=0.8, fk=0.75, bfk=0.6, afk=0.65)
            with (out / "graphs.csv").open(newline="") as file:
                graphs = list(csv.DictReader(file))
            for graph in graphs:
                samples = {
                    version: "".join(
                        f"- Shuffle seed = {seed}, fingerprint = {seed}\n"
                        "- Dist  = 0\n"
                        f"- Touch = 100 % (1 / {graph['vertices']})\n"
                        "- Error = 0\n"
                        f"- Time  = {times[version]}ms\n"
                        for seed in range(1, 101)
                    )
                    for version in VERSIONS
                }
                for version in VERSIONS:
                    fast_path = version in {"f", "bf", "fk", "bfk", "afk"}
                    (out / f"{graph['graph']}.{version}.log").write_text(
                        "name, uuid, driver_version\nGPU, uuid, driver\n"
                        "Source  : 0\n"
                        + ("- Edge graph path = original\n" if fast_path else "")
                        + samples[version]
                        + "- Repeat = 100, Avg Time = 1ms, Failed = 0\n"
                    )

            with contextlib.redirect_stdout(io.StringIO()) as report:
                summarize(out)
            self.assertIn("B+F+K vs A+F+K", report.getvalue())
            self.assertIn("50/50", report.getvalue())
            self.assertIn("8/8", report.getvalue())

            with (out / "graph-results.csv").open(newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 58)
            self.assertAlmostEqual(float(rows[0]["bfk_vs_afk_pct"]), reduction(0.65, 0.6))

            path = out / "dataset0.bfk.log"
            path.write_text(path.read_text().replace("fingerprint = 1", "fingerprint = 999", 1))
            with self.assertRaisesRegex(ValueError, "permutation mismatch"):
                with contextlib.redirect_stdout(io.StringIO()):
                    summarize(out)


if __name__ == "__main__":
    unittest.main()
