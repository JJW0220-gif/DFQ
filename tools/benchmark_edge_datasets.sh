#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if (( $# != 1 )) || [[ ! $1 =~ ^[0-9]+$ ]] || (( ${#1} > 6 )); then
    echo "Usage: bash tools/benchmark_edge_datasets.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
out="$PWD/results/edge-datasets-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
datasets=(amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
inputs=()
for dataset in "${datasets[@]}"; do inputs+=("datasets/csr/$dataset.txt"); done
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
sha256sum dfq_s_2048/bfs.cu tools/shuffle_graph.cuh tools/dfq_balanced_scan.cuh \
    tools/benchmark_edge_crosscheck.sh tools/benchmark_edge_datasets.sh \
    tools/summarize_edge_crosscheck.py tools/benchmark_cuda_identity.cu "${inputs[@]}" > "$out/sha256.txt"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
"$nvcc" -O3 -std=c++17 -arch=sm_120 dfq_s_2048/bfs.cu -o "$out/original"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN dfq_s_2048/bfs.cu -o "$out/adaptive"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE dfq_s_2048/bfs.cu -o "$out/split_rotate"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE dfq_s_2048/bfs.cu -o "$out/adaptive_split_rotate"
printf 'Results: %s\n' "$out"
for ((i=0; i<${#datasets[@]}; ++i)); do
    dataset=${datasets[$i]}
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_edge_crosscheck.sh --run-graph "$out" "$dataset" "${inputs[$i]}" "$((i + offset))" > "$out/$dataset.slurm.log" 2>&1; then
        cat "$out/$dataset.slurm.log" >&2
        echo "Dataset failed: $dataset; partial results retained in $out" >&2
        exit 1
    fi
    cat "$out/$dataset.slurm.log"
done
python3 tools/summarize_edge_crosscheck.py "$out" --eight | tee "$out/summary.md"
