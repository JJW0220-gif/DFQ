#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run-graph ]]; then
    out=$2
    graph=$3
    offset=$4
    versions=(original adaptive adaptive_level balanced)
    "$out/benchmark_cuda_identity" > "$out/$graph.gpu.csv"
    for ((i=0; i<${#versions[@]}; ++i)); do
        version=${versions[$(((i + offset) % ${#versions[@]}))]}
        log="$out/$graph.$version.log"
        cat "$out/$graph.gpu.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$version" \
            "results/load-imbalance-20261215/graphs/$graph.txt" >> "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           [[ $(grep -c '^- BFS host time = .*ms$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $log" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$graph" "$version" "$(grep '^- Repeat' "$log")"
    done
    exit
fi

if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]] || (( ${#1} > 6 )); then
    echo "Usage: bash tools/benchmark_synthetic_scans.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
out="$PWD/results/synthetic-scans-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
graphs=(results/load-imbalance-20261215/graphs/*.txt)
if (( ${#graphs[@]} != 50 )); then
    echo "Expected exactly 50 graphs" >&2
    exit 1
fi
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
sha256sum dfq_s_2048/bfs.cu tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    tools/benchmark_cuda_identity.cu tools/benchmark_synthetic_scans.sh \
    tools/summarize_synthetic_scans.py results/load-imbalance-20261215/measurements.csv \
    results/load-imbalance-20261215/levels.csv "${graphs[@]}" > "$out/sha256.txt"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BENCH_HOST_TIME \
    dfq_s_2048/bfs.cu -o "$out/original"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BENCH_HOST_TIME -DDFQ_ADAPTIVE_SCAN \
    dfq_s_2048/bfs.cu -o "$out/adaptive"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BENCH_HOST_TIME -DDFQ_ADAPTIVE_SCAN -DDFQ_KNOWN_LEVEL \
    dfq_s_2048/bfs.cu -o "$out/adaptive_level"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BENCH_HOST_TIME -DDFQ_BALANCED_SCAN \
    dfq_s_2048/bfs.cu -o "$out/balanced"
printf 'Results: %s\n' "$out"
for ((i=0; i<${#graphs[@]}; ++i)); do
    graph=$(basename "${graphs[$i]}" .txt)
    log="$out/$graph.slurm.log"
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_synthetic_scans.sh --run-graph "$out" "$graph" "$((i + offset))" > "$log" 2>&1; then
        cat "$log" >&2
        echo "Graph failed: $graph; partial results retained in $out" >&2
        exit 1
    fi
    cat "$log"
done
python3 tools/summarize_synthetic_scans.py "$out" | tee "$out/summary.md"
