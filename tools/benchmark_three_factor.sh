#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

versions=(base scan fast level scan_fast scan_level fast_level all)
if [[ ${1:-} == --run-graph ]]; then
    out=$2 graph=$3 input=$4 offset=$5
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
    echo "Usage: bash tools/benchmark_three_factor.sh ORDER_OFFSET" >&2
    exit 2
fi
offset=$((10#$1))
out="$PWD/results/three-factor-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
python3 tools/summarize_three_factor.py prepare "$out"
inputs=(datasets/csr/{amazon0302,appu,com-lj,com-orkut,graph500-scale18-ef16,soc-catster,web-BerkStan,web-Google}.txt)
synthetic=(results/load-imbalance-20261215/graphs/*.txt)
sha256sum dfq_s_2048/bfs.cu tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    tools/benchmark_cuda_identity.cu tools/benchmark_three_factor.sh tools/summarize_three_factor.py \
    "$out/graphs.csv" results/load-imbalance-20261215/graph-summary.csv "${inputs[@]}" "${synthetic[@]}" > "$out/sha256.txt"
common=(-O3 -std=c++17 -arch=sm_120)
"$nvcc" "${common[@]}" tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
for version in "${versions[@]}"; do
    flags=()
    case "$version" in scan|scan_fast|scan_level|all) flags+=(-DDFQ_ADAPTIVE_SCAN);; esac
    case "$version" in fast|scan_fast|fast_level|all) flags+=(-DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH);; esac
    case "$version" in level|scan_level|fast_level|all) flags+=(-DDFQ_KNOWN_LEVEL);; esac
    "$nvcc" "${common[@]}" "${flags[@]}" dfq_s_2048/bfs.cu -o "$out/$version"
done
printf 'Results: %s\n' "$out"
i=0
while IFS=, read -r graph group input vertices edges source max_degree; do
    [[ $graph == graph ]] && continue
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
python3 tools/summarize_three_factor.py summarize "$out" | tee "$out/summary.md"
