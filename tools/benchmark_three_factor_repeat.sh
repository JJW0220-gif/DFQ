#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]] || (( ${#1} > 6 )); then
    echo "Usage: bash tools/benchmark_three_factor_repeat.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
previous="$PWD/results/three-factor-20261215-141343"
sha256sum -c "$previous/sha256.txt" --quiet
out="$PWD/results/three-factor-repeat-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
versions=(base scan fast level scan_fast scan_level fast_level all)
head -n 9 "$previous/graphs.csv" > "$out/graphs.csv"
for v in "${versions[@]}" benchmark_cuda_identity; do
    cp "$previous/$v" "$out/$v"
done
printf '%s\n' "$offset" > "$out/order-offset.txt"
cp "$previous/nvcc.txt" "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
inputs=(datasets/csr/{amazon0302,appu,com-lj,com-orkut,graph500-scale18-ef16,soc-catster,web-BerkStan,web-Google}.txt)
binaries=()
for v in "${versions[@]}" benchmark_cuda_identity; do binaries+=("$out/$v"); done
sha256sum dfq_s_2048/bfs.cu tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    tools/benchmark_three_factor.sh tools/benchmark_three_factor_repeat.sh \
    tools/summarize_three_factor.py "$out/graphs.csv" "${inputs[@]}" "${binaries[@]}" > "$out/sha256.txt"
printf 'Results: %s\n' "$out"
i=0
while IFS=, read -r graph group input vertices edges source max_degree; do
    [[ $graph == graph ]] && continue
    if [[ $group != dataset ]]; then
        echo "Unexpected graph in dataset manifest: $graph" >&2
        exit 1
    fi
    log="$out/$graph.slurm.log"
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_three_factor.sh --run-graph "$out" "$graph" "$input" "$((i + offset))" \
        < /dev/null > "$log" 2>&1; then
        cat "$log" >&2
        echo "Graph failed: $graph; partial results retained in $out" >&2
        exit 1
    fi
    cat "$log"
    i=$((i + 1))
done < "$out/graphs.csv"
if (( i != 8 )); then
    echo "Expected eight datasets; found $i" >&2
    exit 1
fi
python3 tools/summarize_three_factor_repeat.py "$out" "$previous" | tee "$out/summary.md"
