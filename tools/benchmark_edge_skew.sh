#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run-graph ]]; then
    out=$2 graph=$3 offset=$4
    versions=(original split split_rotate original_profile split_profile split_rotate_profile)
    "$out/benchmark_cuda_identity" > "$out/$graph.gpu.csv"
    for ((i=0; i<${#versions[@]}; ++i)); do
        version=${versions[$(((i + offset) % ${#versions[@]}))]}
        repeats=100
        [[ $version == *_profile ]] && repeats=5
        log="$out/$graph.$version.log"
        cat "$out/$graph.gpu.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        DFQ_SHUFFLE=1 DFQ_REPEAT="$repeats" "$out/$version" "$out/graphs/$graph.txt" >> "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != "$repeats" ]] ||
           ! grep -q "^- Repeat = $repeats, Avg Time = .*ms, Failed = 0$" "$log"; then
            echo "BFS validation failed: $log" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$graph" "$version" "$(grep '^- Repeat' "$log")"
    done
    exit
fi

if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]] || (( ${#1} > 6 )); then
    echo "Usage: bash tools/benchmark_edge_skew.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
out="$PWD/results/edge-skew-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
python3 tools/generate_edge_skew.py "$out/graphs"
g++ -O3 -std=c++17 tools/load_imbalance.cpp -o "$out/model"
for graph in uniform moderate hub; do
    "$out/model" --input "$out/graphs/$graph.txt" "$out/model-$graph"
done
sha256sum dfq_s_2048/bfs.cu tools/shuffle_graph.cuh tools/load_imbalance.cpp \
    tools/generate_edge_skew.py tools/benchmark_edge_skew.sh \
    tools/summarize_edge_skew.py tools/benchmark_cuda_identity.cu \
    "$out"/graphs/*.txt > "$out/sha256.txt"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
"$nvcc" -O3 -std=c++17 -arch=sm_120 dfq_s_2048/bfs.cu -o "$out/original"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT dfq_s_2048/bfs.cu -o "$out/split"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE dfq_s_2048/bfs.cu -o "$out/split_rotate"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_PROFILE dfq_s_2048/bfs.cu -o "$out/original_profile"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT -DDFQ_EDGE_PROFILE dfq_s_2048/bfs.cu -o "$out/split_profile"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_PROFILE dfq_s_2048/bfs.cu -o "$out/split_rotate_profile"
printf 'Results: %s\n' "$out"
graphs=(uniform moderate hub)
for ((i=0; i<3; ++i)); do
    graph=${graphs[$i]}
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_edge_skew.sh --run-graph "$out" "$graph" "$((i + offset))" > "$out/$graph.slurm.log" 2>&1; then
        cat "$out/$graph.slurm.log" >&2
        echo "Graph failed: $graph; partial results retained in $out" >&2
        exit 1
    fi
    cat "$out/$graph.slurm.log"
done
python3 tools/summarize_edge_skew.py "$out" | tee "$out/summary.md"
