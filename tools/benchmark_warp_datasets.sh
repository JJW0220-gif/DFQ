#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run-dataset ]]; then
    out=$2
    dataset=$3
    offset=$4
    versions=(base dfq_g_2048 dfq_s_2048 warp_g warp_s balanced_g balanced_s)
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpu.$dataset.csv"
    failed=0
    for ((i=0; i<${#versions[@]}; i++)); do
        v=${versions[$(((i + offset) % ${#versions[@]}))]}
        log="$out/$v.$dataset.log"
        cat "$out/gpu.$dataset.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        if ! DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$v" "datasets/csr/$dataset.txt" >> "$log" 2>&1; then
            echo "Job failed: $v $dataset; see $log" >&2
            failed=1
            continue
        fi
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $v $dataset; see $log" >&2
            failed=1
        else
            printf '%s %s: %s\n' "$v" "$dataset" "$(grep '^- Repeat' "$log")"
        fi
    done
    exit "$failed"
fi

mode=${1:-}
if [[ -n "$mode" && "$mode" != --all-scan-modes ]] || (( $# > 1 )); then
    echo "Usage: bash tools/benchmark_warp_datasets.sh [--all-scan-modes]" >&2
    exit 2
fi
out="$PWD/results/warp-datasets-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
datasets=(amazon0302 com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
versions=(base dfq_g_2048 dfq_s_2048 warp_g warp_s)
if [[ "$mode" == --all-scan-modes ]]; then
    datasets=(amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
    versions+=(balanced_g balanced_s)
fi
"$nvcc" --version > "$out/nvcc.txt"
inputs=()
for dataset in "${datasets[@]}"; do inputs+=("datasets/csr/$dataset.txt"); done
sha256sum base/bfs.cu dfq_g_2048/bfs.cu dfq_s_2048/bfs.cu \
    tools/dfq_warp_scan.cuh tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh "${inputs[@]}" > "$out/sha256.txt"
for v in base dfq_g_2048 dfq_s_2048; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 "$v/bfs.cu" -o "$out/$v"
done
for v in g s; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_WARP_STRIPED_SCAN \
        "dfq_${v}_2048/bfs.cu" -o "$out/warp_$v"
    if [[ "$mode" == --all-scan-modes ]]; then
        "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BALANCED_SCAN \
            "dfq_${v}_2048/bfs.cu" -o "$out/balanced_$v"
    fi
done
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/test_dfq_warp_scan.cu -o "$out/test_dfq_warp_scan"
printf 'Results: %s\n' "$out"
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
    "$out/test_dfq_warp_scan" > "$out/index-test.log" 2>&1

failed=0
if [[ "$mode" == --all-scan-modes ]]; then
    for ((d=0; d<${#datasets[@]}; d++)); do
        dataset=${datasets[$d]}
        job_log="$out/slurm.$dataset.log"
        attempt=0
        while true; do
            if srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
                bash tools/benchmark_warp_datasets.sh --run-dataset "$out" "$dataset" "$d" > "$job_log" 2>&1; then
                break
            fi
            attempt=$((attempt + 1))
            if (( attempt >= 20 )) || ! grep -q QOSMaxSubmitJobPerUserLimit "$job_log"; then
                echo "Dataset job failed: $dataset; see $job_log" >&2
                failed=1
                break
            fi
            sleep 5
        done
        cat "$job_log"
    done
else
for ((d=0; d<${#datasets[@]}; d++)); do
    dataset=${datasets[$d]}
    for ((i=0; i<${#versions[@]}; i++)); do
        v=${versions[$(((i + d) % ${#versions[@]}))]}
        log="$out/$v.$dataset.log"
        attempt=0
        while true; do
            if srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
                bash -c 'set -e; nvidia-smi --query-gpu=name,uuid,driver_version --format=csv; export DFQ_SHUFFLE=1 DFQ_REPEAT=100; exec "$@"' \
                _ "$out/$v" "datasets/csr/$dataset.txt" > "$log" 2>&1; then
                break
            fi
            attempt=$((attempt + 1))
            if (( attempt >= 20 )) || ! grep -q QOSMaxSubmitJobPerUserLimit "$log"; then
                echo "Job failed: $v $dataset; see $log" >&2
                failed=1
                break
            fi
            sleep 5
        done
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $v $dataset; see $log" >&2
            failed=1
        else
            printf '%s %s: %s\n' "$v" "$dataset" "$(grep '^- Repeat' "$log")"
        fi
    done
done
fi
summary_args=("$out")
if [[ -n "$mode" ]]; then summary_args+=("$mode"); fi
if ! python3 tools/summarize_warp_datasets.py "${summary_args[@]}" > "$out/summary.md"; then
    echo "Summary validation failed; inspect $out/*.log" >&2
    exit 1
fi
cat "$out/summary.md"
exit "$failed"
