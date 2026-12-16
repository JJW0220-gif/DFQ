#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run-graph ]]; then
    out=$2 graph=$3 input=$4 offset=$5
    versions=(original adaptive split_rotate adaptive_split_rotate)
    "$out/benchmark_cuda_identity" > "$out/$graph.gpu.csv"
    for ((i=0; i<${#versions[@]}; ++i)); do
        version=${versions[$(((i + offset) % ${#versions[@]}))]}
        log="$out/$graph.$version.log"
        cat "$out/$graph.gpu.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$version" "$input" >> "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "BFS validation failed: $log" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$graph" "$version" "$(grep '^- Repeat' "$log")"
    done
    exit
fi

if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]] || (( ${#1} > 6 )); then
    echo "Usage: bash tools/benchmark_edge_crosscheck.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
out="$PWD/results/edge-crosscheck-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
inputs=(results/load-imbalance-20261215/graphs/star-83968.txt datasets/csr/appu.txt)
graphs=(star-83968 appu)
sha256sum dfq_s_2048/bfs.cu tools/shuffle_graph.cuh tools/dfq_balanced_scan.cuh tools/benchmark_edge_crosscheck.sh \
    tools/summarize_edge_crosscheck.py tools/benchmark_cuda_identity.cu "${inputs[@]}" > "$out/sha256.txt"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
"$nvcc" -O3 -std=c++17 -arch=sm_120 dfq_s_2048/bfs.cu -o "$out/original"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN dfq_s_2048/bfs.cu -o "$out/adaptive"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE dfq_s_2048/bfs.cu -o "$out/split_rotate"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE dfq_s_2048/bfs.cu -o "$out/adaptive_split_rotate"
printf 'Results: %s\n' "$out"
for ((i=0; i<2; ++i)); do
    graph=${graphs[$i]}
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_edge_crosscheck.sh --run-graph "$out" "$graph" "${inputs[$i]}" "$((i + offset))" > "$out/$graph.slurm.log" 2>&1; then
        cat "$out/$graph.slurm.log" >&2
        echo "Graph failed: $graph; partial results retained in $out" >&2
        exit 1
    fi
    cat "$out/$graph.slurm.log"
done
python3 tools/summarize_edge_crosscheck.py "$out" | tee "$out/summary.md"
