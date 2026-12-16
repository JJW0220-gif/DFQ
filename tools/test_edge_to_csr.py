import itertools
import pathlib
import subprocess
import tempfile
import unittest


class EdgeToCsrTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.binary = pathlib.Path(cls.temp.name) / "converter"
        source = pathlib.Path(__file__).with_name("edge_to_csr.cpp")
        subprocess.run(
            ["g++", "-std=c++17", "-O2", str(source), "-o", str(cls.binary)],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def convert(self, output, data, direction, fmt, vertices):
        return subprocess.run(
            [str(self.binary), str(output), direction, fmt, str(vertices), "42"],
            input=data,
            text=True,
            capture_output=True,
        )

    def assert_graph(self, output, expected_vertices, expected_edges):
        values = list(map(int, output.read_text().split()))
        n, m, source = values[:3]
        self.assertEqual(n, expected_vertices)
        self.assertEqual(m, len(expected_edges))
        self.assertTrue(0 <= source < n)
        nodes = list(zip(values[3 : 3 + 2 * n : 2], values[4 : 3 + 2 * n : 2]))
        edge_values = values[3 + 2 * n :]
        self.assertEqual(len(edge_values), 2 * m)
        actual = []
        next_offset = 0
        for u, (start, length) in enumerate(nodes):
            self.assertEqual(start, next_offset)
            for i in range(start, start + length):
                actual.append((u, edge_values[2 * i]))
                self.assertEqual(edge_values[2 * i + 1], 1)
            next_offset += length
        self.assertEqual(next_offset, m)
        self.assertTrue(
            any(
                sorted(actual) == sorted((p[u], p[v]) for u, v in expected_edges)
                for p in itertools.permutations(range(n))
            )
        )

    def test_directed_matrix_preserves_isolated_vertices_and_edges(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "graph"
            data = "%%MatrixMarket matrix coordinate real general\n4 4 3\n1 2 0.5\n2 2 1\n3 2 9\n"
            result = self.convert(path, data, "directed", "matrix", 4)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assert_graph(path, 4, [(0, 1), (1, 1), (2, 1)])
            self.assertNotEqual(self.convert(path, data, "directed", "matrix", 4).returncode, 0)

    def test_undirected_edges_and_self_loop(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "graph"
            result = self.convert(path, "# graph\n0 1\n1 2\n2 2\n", "undirected", "edge", 3)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assert_graph(path, 3, [(0, 1), (1, 0), (1, 2), (2, 1), (2, 2)])

    def test_truncated_matrix_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "graph"
            result = self.convert(path, "3 3 2\n1 2 3\n", "directed", "matrix", 3)
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
