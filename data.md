# BFS benchmark datasets

The local `datasets/csr/` directory contains inputs for the BFS executables.
For example, from the repository root:

```sh
./base/bfs datasets/csr/amazon0302.txt
./dfq_s_2048/bfs datasets/csr/graph500-scale18-ef16.txt
```

The `datasets/` directory is ignored by Git because the data is large; it will
not be present in a fresh clone. The original archives and the Graph500
generator are in `datasets/raw/`. The BFS programs launch 82 CTAs with 1024
threads each, matching the paper's main RTX 3090 setup. Cooperative launch
requires a GPU that can run all 82 CTAs concurrently; a smaller device may
reject the launch. Running on an RTX 5090 keeps the same launch dimensions,
but does not reproduce the paper's GPU hardware or necessarily use the
entire device.

Rebuild after changing a CUDA source file, for example:

```sh
nvcc -O3 -arch=sm_120 base/bfs.cu -o base/bfs
```

`sm_120` targets the RTX 5090; for an RTX 3090, use `sm_86` instead.

## Per-run vertex reshuffling

`bash tools/run_reshuffle.sh` compiles the three non-dynamic versions, tests
the permutation implementation, and sequentially submits one Slurm GPU job per
version and dataset. Each job runs 100 BFS trials with `DFQ_SHUFFLE=1` and
`DFQ_REPEAT=100`. Each trial uses an independently seeded permutation (seeds
1–100); all three implementations use the same permutations and original
source vertex. The graph is remapped on the GPU before timing, and every result
is compared against CPU BFS, including unreachable vertices. Logs contain
permutation fingerprints and individual timings under the ignored `results/`
directory. `python3 tools/summarize_reshuffle.py RESULTS_DIRECTORY` verifies
the fingerprints and results before calculating the means.

The paper states that node numbers were first shuffled and that experiments
were run 100 times; it does not explicitly say whether the graph was reshuffled
for every run. This benchmark uses per-run reshuffling as requested.

## Experimental work balancing

`bash tools/benchmark_steal.sh` builds the existing baselines and experimental
DFQ-G variants, then runs three rounds of the same 100 appu permutations on
one Slurm GPU allocation. It also checks two larger graphs and runs an
instrumented stealing build. Results and binaries are saved under `results/`.
`python3 tools/summarize_steal.py RESULTS_DIRECTORY` checks the appu runs and
prints the means.

Compile the queue-stealing variant with, for example,
`-DDFQ_STEAL_BATCH=32`. Each CTA first claims from its own global sub-queue,
then cyclically scans other sub-queues, claiming batches with an atomic cursor.
Adding `-DDFQ_CHUNK_SCHEDULER` instead selects a global batch scheduler over
the sub-queues; this is dynamic scheduling, not queue stealing. The experiments
use 82 CTAs. `-DDFQ_STEAL_STATS` instruments the queue-stealing variant; do
not use its timings for comparisons.

The experimental kernels use 16-bit atomic compare-and-swap for distance
updates and an atomic termination flag. Existing baseline kernels retain their
original non-atomic distance and termination accesses. Thus the comparison
includes this correctness-related implementation difference as well as
scheduling differences. `result.md` records the results and limitations.

## Experimental scan scheduling

Compile either non-dynamic DFQ implementation with `-DDFQ_WARP_STRIPED_SCAN`
to distribute consecutive 32-node ranges across CTAs, or with
`-DDFQ_BALANCED_SCAN` to split vertices into contiguous CTA ranges differing
in size by at most one. These options are mutually exclusive and cannot be
combined with `DFQ_STEAL_BATCH`. The default build still uses the original
CTA-contiguous scan.

`bash tools/benchmark_warp_scan.sh` builds BASE, the original, striped and
balanced DFQ variants, and an index coverage test. It runs five rounds of 100 appu
permutations in a Slurm GPU allocation, then checks larger graphs and collects
CTA frontier counts in separately instrumented builds. The instrumented builds
are not used for timings. Logs and binaries are saved under `results/`;
`python3 tools/summarize_warp_scan.py RESULTS_DIRECTORY` validates and
summarizes them. These variants retain the original kernels' non-atomic
`cost`/`done` accesses; passing validation does not eliminate the race risk.

`bash tools/benchmark_warp_datasets.sh` compares BASE, the original DFQ
implementations, and both striped variants on the seven datasets other than
appu. It submits one Slurm job per version and dataset, with 100 freshly
shuffled trials per job. It validates every trial and permutation fingerprint;
`python3 tools/summarize_warp_datasets.py RESULTS_DIRECTORY` regenerates the
comparison. Run `python3 tools/test_summarize_warp_datasets.py` for report
validation tests. Each comparison is from one job per version, so small
differences need repeated independent jobs before drawing firm conclusions.

`bash tools/benchmark_warp_datasets.sh --all-scan-modes` compares all three
scan modes on all eight datasets, running the seven versions sequentially in
one GPU allocation per dataset. Its summarizer verifies the physical GPU UUID
for every version within each dataset. This reduces GPU-to-GPU differences but
does not eliminate order or system-load effects; repeat independent jobs to
confirm small differences.

## Experimental DFQ-S optimization

Compile DFQ-S with `-DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 -DDFQ_KNOWN_LEVEL`
to select balanced scanning for graphs no larger than the total number of
threads, use a 4096-entry shared queue per CTA, and use the current BFS level
to compute discovered distances. The default build remains unchanged. This
experimental kernel retains the original non-atomic `cost`/`done` accesses;
passing tests does not establish freedom from data races.

`bash tools/benchmark_aggregate_s.sh --known-level` compares this combination
with original DFQ-S and the same combination without `DFQ_KNOWN_LEVEL`, using
one GPU allocation per dataset and 100 shared reshuffle seeds. Set
`DFQ_ORDER_OFFSET` to 0, 1 or 2 to rotate the execution order between runs.
Other modes (`--tile-sizes`, `--queue-sizes`, `--queue-intermediate`, or no
option) test the alternatives documented in `result.md`. GPU identity is
queried through CUDA, and the kernel driver version from `/proc`, so an NVML
failure is not silently treated as a successful `nvidia-smi` query. Logs,
driver information, checksums and binaries are saved under `results/`.
Use `python3 tools/test_summarize_aggregate_s.py` to test report validation.
`--ablation` runs all eight combinations of adaptive scanning, 4096-entry
queue and known-level updates; `DFQ_ORDER_OFFSET=4` rotates their execution
order for a repeat. Its report includes single-factor and leave-one-out time
reductions, which are conditional effects rather than additive contributions.

## CTA load imbalance study

See [load-imbalance-study.md](./load-imbalance-study.md) for the modeled CTA
scan, frontier, and edge imbalance metrics and the 50 synthetic graph results.
The model uses CPU BFS and the kernel's vertex assignment; it is not measured
GPU idle time. The report includes reproduction commands and CSV data links.

## Sources and interpretation

| Input | Source | Interpretation |
| --- | --- | --- |
| amazon0302 | [SNAP](https://snap.stanford.edu/data/amazon0302.html) | Directed |
| appu | [SuiteSparse Simon/appu](https://sparse.tamu.edu/Simon/appu) | Matrix row to column, directed; weights ignored |
| com-lj | [SNAP](https://snap.stanford.edu/data/com-LiveJournal.html) | Undirected |
| com-orkut | [SNAP](https://snap.stanford.edu/data/com-Orkut.html) | Undirected |
| graph500-scale18-ef16 | [Graph500 generator](https://github.com/graph500/graph500) | Undirected; scale 18, edge factor 16 |
| soc-catster | [Network Repository](https://nrvis.com/download/data/soc/soc-catster.zip) | Undirected; assumed to be the paper's `soc-castor` |
| web-BerkStan | [SNAP](https://snap.stanford.edu/data/web-BerkStan.html) | Directed |
| web-Google | [SNAP](https://snap.stanford.edu/data/web-Google.html) | Directed |

The paper does not specify the original permutation or Graph500 seeds. These
inputs use shuffle seed 42 and Graph500 seeds 1 and 2, so they are not claimed
to be identical to the paper's graphs. The converter preserves duplicate edges
and self-loops; for undirected graphs it adds the reverse of each non-self edge.
It chooses a maximum-out-degree vertex as the BFS source, not a source verified
against the paper. These preprocessing choices can affect measured performance.

Each file starts with `vertices edges source`, followed by one `offset degree`
pair per vertex and one `neighbor 1` pair per adjacency entry. The second edge
value is ignored by the existing BFS programs.

## Recreate CSR inputs from downloaded archives

The commands below require a C/C++ compiler, Python 3, gzip and tar. They refuse
to overwrite an existing output or `.tmp` file. Run from the repository root:

```sh
set -euo pipefail
g++ -O3 -std=c++17 tools/edge_to_csr.cpp -o tools/edge_to_csr
cc -O3 -std=c99 -Idatasets/raw/graph500-generator/generator \
  tools/graph500_edges.c \
  datasets/raw/graph500-generator/generator/{graph_generator,make_graph,splittable_mrg,utils}.c \
  -o tools/graph500_edges
mkdir -p datasets/csr
gzip -cd datasets/raw/amazon0302.txt.gz | tools/edge_to_csr datasets/csr/amazon0302.txt directed edge 0 42
tar -xOzf datasets/raw/appu.tar.gz appu/appu.mtx | tools/edge_to_csr datasets/csr/appu.txt directed matrix 14000 42
gzip -cd datasets/raw/com-lj.ungraph.txt.gz | tools/edge_to_csr datasets/csr/com-lj.txt undirected edge 0 42
gzip -cd datasets/raw/com-orkut.ungraph.txt.gz | tools/edge_to_csr datasets/csr/com-orkut.txt undirected edge 0 42
tools/graph500_edges | tools/edge_to_csr datasets/csr/graph500-scale18-ef16.txt undirected edge 262144 42
python3 -c 'import sys,zipfile,shutil; z=zipfile.ZipFile("datasets/raw/soc-catster.zip"); shutil.copyfileobj(z.open("soc-catster.edges"),sys.stdout.buffer)' | tools/edge_to_csr datasets/csr/soc-catster.txt undirected edge 0 42
gzip -cd datasets/raw/web-BerkStan.txt.gz | tools/edge_to_csr datasets/csr/web-BerkStan.txt directed edge 0 42
gzip -cd datasets/raw/web-Google.txt.gz | tools/edge_to_csr datasets/csr/web-Google.txt directed edge 0 42
```

The Graph500 generator revision used here is
`f89d643ce4aaae9a823d310c6ab2dd10e3d2982c`. `datasets/raw/SHA256SUMS`
records checksums of the downloaded archives. A failed conversion can leave a
`.tmp` file; inspect and remove that specific partial file before retrying.
Run `python3 tools/test_edge_to_csr.py` for converter tests. To check a CSR:

```sh
g++ -O3 -std=c++17 tools/verify_csr.cpp -o tools/verify_csr
tools/verify_csr datasets/csr/amazon0302.txt
```

## Synthetic scan GPU experiments

First generate the 50-graph corpus following
[load-imbalance-study.md](./load-imbalance-study.md). The GPU runner expects it
at `results/load-imbalance-20261215/`, and requires Slurm and CUDA. From the
repository root:

```sh
bash tools/benchmark_synthetic_scans.sh 0
bash tools/benchmark_synthetic_scans.sh 2
python3 tools/test_summarize_synthetic_scans.py
```

The offset rotates the order of the four versions; both runs reuse seeds 1–100.
Each graph runs in its own GPU allocation. Logs, SHA256 checksums, per-sample
kernel and host-observed BFS timings, and summaries are written under
`results/synthetic-scans-*`; results are not tracked by Git. Revalidate a run
with `python3 tools/summarize_synthetic_scans.py RESULTS_DIRECTORY`. Host timing
excludes graph loading, shuffling and result verification; see
[result.md](./result.md) for the complete measurement scope and limitations.

## Controlled edge-skew experiments

The following GPU experiments generate three directed graphs with matching
vertex, edge, reachability and per-level frontier counts. They compare the
original kernel with experimental fixed and rotating cross-CTA edge splitting;
the profiling builds separately count edges and measure instrumented levels.
The experimental flags are off by default and retain the original kernel's
existing data-race risks.

```sh
bash tools/benchmark_edge_skew.sh 0
bash tools/benchmark_edge_skew.sh 3
python3 tools/test_edge_skew.py
```

For the additional star and appu checks, first prepare the synthetic corpus
above and `datasets/csr/appu.txt`, then run:

```sh
bash tools/benchmark_edge_crosscheck.sh 0
bash tools/benchmark_edge_crosscheck.sh 2
```

For the same four-version comparison on all eight original datasets:

```sh
bash tools/benchmark_edge_datasets.sh 0
bash tools/benchmark_edge_datasets.sh 2
python3 tools/summarize_edge_crosscheck.py RESULTS_DIRECTORY --eight
python3 tools/summarize_edge_degrees.py datasets/csr/*.txt
```

The degree statistics describe the entire CSR input, not GPU work or only
reachable vertices.

These commands require Slurm and CUDA. Results, graph inputs and raw logs are
written under Git-ignored `results/edge-skew-*`, `results/edge-crosscheck-*`,
and `results/edge-datasets-*`.
Revalidate a completed directory with the corresponding
`tools/summarize_edge_skew.py` or `tools/summarize_edge_crosscheck.py`.
See [result.md](./result.md) for timing definitions and negative results.

## Adaptive edge-splitting experiments

The following runs compare six DFQ-S variants on the eight datasets, and on
maximum-degree, median-degree and three seeded random sources for Graph500 and
soc-catster. The second run rotates the version order; both reuse shuffle seeds
1–100. Source runs also collect separately instrumented per-level data.

```sh
bash tools/benchmark_adaptive_edge.sh datasets 0
bash tools/benchmark_adaptive_edge.sh datasets 3
bash tools/benchmark_adaptive_edge.sh sources 0
bash tools/benchmark_adaptive_edge.sh sources 3
python3 tools/summarize_adaptive_edge.py RESULTS_DIRECTORY datasets  # or sources
python3 tools/test_summarize_adaptive_edge.py
```

These require Slurm, CUDA and the CSR inputs above. Results and binaries are
written under Git-ignored `results/adaptive-edge-*`. The experimental flags
are disabled by default. The graph fast path selects the non-splitting kernel
when the entire graph has no vertex of degree at least 2048. The level-adaptive
prototype additionally splits only when `H > 0`, `Eh > 8192`, and
`100 * Eh > 10 * Ef`; these are initial experimental thresholds, not tuned
constants. Profiling times include instrumentation and synchronization, and
are not neighbor-only timings. Kernel timings exclude graph loading, including
the graph-wide degree check. Existing non-atomic `cost`/`done` accesses remain
a data-race risk. See [result.md](./result.md) for negative results and further
measurement limitations.

## Three-factor ablation

### A, F and K: code and usage

The three factors are compile-time options in
[dfq_s_2048/bfs.cu](./dfq_s_2048/bfs.cu). They are **off by default**;
building without their flags retains the original DFQ-S behavior.

| Factor | Source locations | Compile flags | Behavior |
| --- | --- | --- | --- |
| A: adaptive scanning | `CUDA_BFS_KERNEL_CG_NEW` in [bfs.cu](./dfq_s_2048/bfs.cu), and `dfq_balanced_scan_bounds` in [dfq_balanced_scan.cuh](./tools/dfq_balanced_scan.cuh) | `-DDFQ_ADAPTIVE_SCAN` | If the graph has at most `gridDim.x * blockDim.x` vertices, divide its vertices into nearly equal contiguous CTA ranges. Otherwise use the original scan assignment. With the benchmark's 82 CTAs and 1024 threads, the threshold is 83,968 vertices. |
| F: graph fast path and rotating splitting | CSR degree reading, kernel dispatch and splitting in [bfs.cu](./dfq_s_2048/bfs.cu) | `-DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH` | During input loading, find the maximum out-degree of the entire graph. Below 2048, dispatch the kernel without splitting; otherwise, collect frontier vertices of degree at least 2048 and distribute their neighbor lists across CTAs with rotating starting positions. A layer with no such vertices skips the post-splitting barrier. |
| K: known level | `VISIT_tiled` and the split-edge visiting loop in [bfs.cu](./dfq_s_2048/bfs.cu) | `-DDFQ_KNOWN_LEVEL` | Set a discovered vertex's distance to the current BFS iteration `iter + 1`, instead of reading the frontier vertex's distance and adding one. This does not require knowing the graph's maximum BFS depth in advance. |

F is the **combined** splitting and graph-fast-path strategy used in the
ablation, not the fast path alone. `DFQ_EDGE_FASTPATH` and `DFQ_EDGE_ROTATE`
each require `DFQ_EDGE_SPLIT`. The separate `DFQ_EDGE_LEVEL_ADAPTIVE` option
is not part of F or the three-factor ablation. The default queue capacity is
2048; these factors do not enable the 4096-entry queue.

For example, build and run the complete A+F+K version on an RTX 5090:

```sh
nvcc -O3 -std=c++17 -arch=sm_120 \
  -DDFQ_ADAPTIVE_SCAN \
  -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH \
  -DDFQ_KNOWN_LEVEL \
  dfq_s_2048/bfs.cu -o dfq_s_2048/bfs_afk
DFQ_SHUFFLE=1 DFQ_REPEAT=100 ./dfq_s_2048/bfs_afk datasets/csr/appu.txt
```

Select any combination by including only the corresponding factor's flags;
omit all flags for Base. `DFQ_SHUFFLE=1` and `DFQ_REPEAT=100` are optional
runtime settings for the experiment: they run seeds 1–100 and validate every
result against CPU BFS. They are not needed to enable A, F or K. The
cooperative kernel requires a GPU capable of running all 82 CTAs concurrently;
use an appropriate `-arch` for the target GPU. These experimental versions
retain the original non-atomic `cost`/`done` accesses, so validation does not
prove freedom from data races.

The [ablation runner](./tools/benchmark_three_factor.sh) maps the eight
versions `base`, `scan`, `fast`, `level`, `scan_fast`, `scan_level`,
`fast_level` and `all` to Base, A, F, K, A+F, A+K, F+K and A+F+K respectively.

### Reproduce the ablation

After preparing the eight CSR datasets and the 50-graph corpus above, run:

```sh
bash tools/benchmark_three_factor.sh 0
bash tools/benchmark_three_factor.sh 4
python3 tools/summarize_three_factor.py summarize RESULTS_DIRECTORY
python3 tools/test_summarize_three_factor.py
```

Each run compares all eight combinations of adaptive scanning, graph fast path
with rotating edge splitting, and known-level updates. The second offset rotates
execution order; both runs reuse shuffle seeds 1–100. Every graph has one
Slurm allocation per run, and all eight versions use the same GPU and
permutations within that allocation. The fast-path factor is a composite
split-and-dispatch strategy, not an isolated measurement of dispatch.
Outputs and checksums are saved in Git-ignored `results/three-factor-*`;
[record.md](./record.md) explains the timing scope and results.

To repeat just the eight datasets with the first batch's saved binaries and a
third execution-order offset, run `bash tools/benchmark_three_factor_repeat.sh 2`.
It requires the first batch directory and its original inputs. Revalidate with
`python3 tools/summarize_three_factor_repeat.py RESULTS_DIRECTORY results/three-factor-20261215-141343`.
