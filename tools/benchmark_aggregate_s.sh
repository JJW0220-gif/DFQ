#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run-dataset ]]; then
    out=$2
    dataset=$3
    offset=$4
    mode=$5
    if [[ $mode == tile-sizes ]]; then
        versions=(original_s tile8_adaptive_s tile16_adaptive_s)
    elif [[ $mode == queue-sizes ]]; then
        versions=(original_s queue4096_adaptive_s queue8192_adaptive_s)
    elif [[ $mode == queue-intermediate ]]; then
        versions=(original_s queue3072_adaptive_s queue6144_adaptive_s)
    elif [[ $mode == known-level ]]; then
        versions=(original_s queue4096_adaptive_s level4096_adaptive_s)
    elif [[ $mode == ablation ]]; then
        versions=(original_s adaptive_s queue4096_s known_level_s adaptive_queue_s adaptive_level_s queue_level_s full_s)
    else
        versions=(original_s aggregate_adaptive_s)
    fi
    "$out/benchmark_cuda_identity" > "$out/gpu.$dataset.csv"
    for ((i=0; i<${#versions[@]}; i++)); do
        v=${versions[$(((i + offset) % ${#versions[@]}))]}
        log="$out/$v.$dataset.log"
        cat "$out/gpu.$dataset.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$v" "datasets/csr/$dataset.txt" >> "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $log" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$v" "$dataset" "$(grep '^- Repeat' "$log")"
    done
    exit
fi

mode=${1:-aggregate}
if (( $# > 1 )) || [[ $mode != aggregate && $mode != --tile-sizes && $mode != --queue-sizes && $mode != --queue-intermediate && $mode != --known-level && $mode != --ablation ]]; then
    echo "Usage: bash tools/benchmark_aggregate_s.sh [--tile-sizes|--queue-sizes|--queue-intermediate|--known-level|--ablation]" >&2
    exit 2
fi
if [[ $mode == --tile-sizes ]]; then mode=tile-sizes; fi
if [[ $mode == --queue-sizes ]]; then mode=queue-sizes; fi
if [[ $mode == --queue-intermediate ]]; then mode=queue-intermediate; fi
if [[ $mode == --known-level ]]; then mode=known-level; fi
if [[ $mode == --ablation ]]; then mode=ablation; fi
out="$PWD/results/aggregate-s-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
order_offset=${DFQ_ORDER_OFFSET:-0}
if [[ ! $order_offset =~ ^[0-9]+$ ]] || (( ${#order_offset} > 6 )); then
    echo "DFQ_ORDER_OFFSET must be a non-negative integer of at most 6 digits" >&2
    exit 2
fi
order_offset=$((10#$order_offset))
printf '%s\n' "$order_offset" > "$out/order-offset.txt"
datasets=(amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
inputs=()
for dataset in "${datasets[@]}"; do inputs+=("datasets/csr/$dataset.txt"); done
"$nvcc" --version > "$out/nvcc.txt"
sha256sum dfq_s_2048/bfs.cu tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    tools/benchmark_cuda_identity.cu tools/benchmark_aggregate_s.sh \
    tools/summarize_aggregate_s.py "${inputs[@]}" > "$out/sha256.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
ldconfig -p | grep -E 'libnvidia-ml.so.1|libcuda.so.1' > "$out/driver-library-paths.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
"$nvcc" -O3 -std=c++17 -arch=sm_120 dfq_s_2048/bfs.cu -o "$out/original_s"
if [[ $mode == tile-sizes ]]; then
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DTILE_LOG_A=3 \
        dfq_s_2048/bfs.cu -o "$out/tile8_adaptive_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DTILE_LOG_A=4 \
        dfq_s_2048/bfs.cu -o "$out/tile16_adaptive_s"
elif [[ $mode == queue-sizes ]]; then
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 \
        dfq_s_2048/bfs.cu -o "$out/queue4096_adaptive_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=8192 \
        dfq_s_2048/bfs.cu -o "$out/queue8192_adaptive_s"
elif [[ $mode == queue-intermediate ]]; then
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=3072 \
        dfq_s_2048/bfs.cu -o "$out/queue3072_adaptive_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=6144 \
        dfq_s_2048/bfs.cu -o "$out/queue6144_adaptive_s"
elif [[ $mode == known-level ]]; then
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 \
        dfq_s_2048/bfs.cu -o "$out/queue4096_adaptive_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/level4096_adaptive_s"
elif [[ $mode == ablation ]]; then
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN \
        dfq_s_2048/bfs.cu -o "$out/adaptive_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DFTR_SIZE_A=4096 \
        dfq_s_2048/bfs.cu -o "$out/queue4096_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/known_level_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 \
        dfq_s_2048/bfs.cu -o "$out/adaptive_queue_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/adaptive_level_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DFTR_SIZE_A=4096 -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/queue_level_s"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DFTR_SIZE_A=4096 -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/full_s"
else
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_ADAPTIVE_SCAN -DDFQ_WARP_AGGREGATE_QUEUE \
        dfq_s_2048/bfs.cu -o "$out/aggregate_adaptive_s"
fi
printf 'Results: %s\n' "$out"
failed=0
for ((d=0; d<${#datasets[@]}; d++)); do
    dataset=${datasets[$d]}
    log="$out/slurm.$dataset.log"
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_aggregate_s.sh --run-dataset "$out" "$dataset" "$((d + order_offset))" "$mode" > "$log" 2>&1; then
        echo "Dataset job failed: $dataset; see $log" >&2
        failed=1
    fi
    cat "$log"
done
if (( failed )); then
    echo "Benchmark incomplete; see $out" >&2
    exit 1
fi
summary_args=("$out")
if [[ $mode != aggregate ]]; then summary_args+=("--$mode"); fi
python3 tools/summarize_aggregate_s.py "${summary_args[@]}" | tee "$out/summary.md"
