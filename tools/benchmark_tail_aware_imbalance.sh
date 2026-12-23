#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

variants=(base adaptive tail_aware afk tail_aware_afk)

if [[ ${1:-} == --run-one ]]; then
    if (( $# != 3 )); then
        echo "Usage: benchmark_tail_aware_imbalance.sh --run-one RESULTS_DIR GRAPH" >&2
        exit 2
    fi
    out=$2
    input=$3
    graph=${input##*/}
    graph=${graph%.txt}
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv,noheader \
        > "$out/$graph.gpu.csv"
    for variant in "${variants[@]}"; do
        log="$out/$graph.$variant.log"
        env DFQ_SHUFFLE=1 DFQ_REPEAT=5 "$out/bfs_$variant" "$input" > "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 5 ]]; then
            cat "$log" >&2
            echo "BFS validation failed: $log" >&2
            exit 1
        fi
    done
    exit
fi

if [[ ${1:-} == --run-batch ]]; then
    if (( $# < 3 )); then
        echo "Usage: benchmark_tail_aware_imbalance.sh --run-batch RESULTS_DIR GRAPH..." >&2
        exit 2
    fi
    out=$2
    shift 2
    for input in "$@"; do
        bash tools/benchmark_tail_aware_imbalance.sh --run-one "$out" "$input"
    done
    exit
fi

if [[ ${1:-} == --help ]]; then
    echo "Usage: bash tools/benchmark_tail_aware_imbalance.sh [RESULTS_DIR]"
    echo "       bash tools/benchmark_tail_aware_imbalance.sh --resume RESULTS_DIR"
    exit
fi
resume=0
if [[ ${1:-} == --resume ]]; then
    resume=1
    shift
fi
if (( $# > 1 )); then
    echo "Usage: bash tools/benchmark_tail_aware_imbalance.sh [RESULTS_DIR]" >&2
    exit 2
fi

out=${1:-"$PWD/results/tail-aware-imbalance-$(date +%Y%m%d-%H%M%S)"}
[[ $out == /* ]] || out="$PWD/$out"
graphs="$PWD/results/load-imbalance-20261215/graphs"
inputs=("$graphs"/*.txt)
if (( ${#inputs[@]} != 50 )); then
    echo "Expected 50 synthetic graph files in $graphs; found ${#inputs[@]}" >&2
    exit 1
fi
if (( resume )); then
    for variant in "${variants[@]}"; do
        if [[ ! -x $out/bfs_$variant ]]; then
            echo "Cannot resume; missing profiled binary $out/bfs_$variant" >&2
            exit 1
        fi
    done
    if [[ ! -f $out/graphs.csv ]]; then
        echo "Cannot resume; missing graph manifest in $out" >&2
        exit 1
    fi
else
    if [[ -e $out ]]; then
        echo "Results directory already exists: $out" >&2
        exit 1
    fi
    mkdir -p "$out"
    cp results/load-imbalance-20261215/graph-summary.csv "$out/graphs.csv"

    nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
    common=(-O3 -std=c++17 -arch=sm_120 -DDFQ_EDGE_PROFILE)
    "$nvcc" "${common[@]}" dfq_s_2048/bfs.cu -o "$out/bfs_base"
    "$nvcc" "${common[@]}" -DDFQ_ADAPTIVE_SCAN \
        dfq_s_2048/bfs.cu -o "$out/bfs_adaptive"
    "$nvcc" "${common[@]}" -DDFQ_BALANCED_SCAN \
        dfq_s_2048/bfs.cu -o "$out/bfs_tail_aware"
    "$nvcc" "${common[@]}" -DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT \
        -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/bfs_afk"
    "$nvcc" "${common[@]}" -DDFQ_BALANCED_SCAN -DDFQ_EDGE_SPLIT \
        -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH -DDFQ_KNOWN_LEVEL \
        dfq_s_2048/bfs.cu -o "$out/bfs_tail_aware_afk"
fi

remaining=()
for input in "${inputs[@]}"; do
    graph=${input##*/}
    graph=${graph%.txt}
    complete=1
    for variant in "${variants[@]}"; do
        if [[ ! -f $out/$graph.$variant.log ]] ||
           [[ $(grep -c '^- Error = 0$' "$out/$graph.$variant.log") != 5 ]]; then
            complete=0
            break
        fi
    done
    if [[ ! -f $out/$graph.gpu.csv ]]; then complete=0; fi
    if (( ! complete )); then remaining+=("$input"); fi
done

for ((i = 0; i < ${#remaining[@]}; i += 8)); do
    batch=("${remaining[@]:i:8}")
    log="$out/batch-$((i / 8 + 1)).slurm.log"
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_tail_aware_imbalance.sh --run-batch "$out" "${batch[@]}" \
        < /dev/null > "$log" 2>&1; then
        cat "$log" >&2
        echo "Batch failed; partial results retained in $out; rerun with --resume" >&2
        exit 1
    fi
    printf 'Profiled graphs %d-%d of %d\n' "$((i + 1))" "$((i + ${#batch[@]}))" "${#remaining[@]}"
done

sha256sum tools/benchmark_tail_aware_imbalance.sh tools/summarize_tail_aware_imbalance.py \
    tools/test_summarize_tail_aware_imbalance.py tools/summarize_afk_imbalance.py \
    dfq_s_2048/bfs.cu tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    "$out"/bfs_* "$out/graphs.csv" "${inputs[@]}" > "$out/sha256.txt"
python3 tools/summarize_tail_aware_imbalance.py "$out"
