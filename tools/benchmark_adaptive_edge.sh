#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

versions=(original adaptive split_rotate adaptive_split_rotate adaptive_edge_fast adaptive_edge_level)
profiles=(original adaptive split_rotate adaptive_split_rotate adaptive_edge_level)

if [[ ${1:-} == --run ]]; then
    out=$2 graph=$3 input=$4 source=$5 offset=$6 profile=$7
    "$out/benchmark_cuda_identity" > "$out/$graph.gpu.csv"
    for ((i=0; i<${#versions[@]}; ++i)); do
        version=${versions[$(((i + offset) % ${#versions[@]}))]}
        log="$out/$graph.$version.log"
        cat "$out/$graph.gpu.csv" > "$log"
        printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
        DFQ_SOURCE="$source" DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$version" "$input" >> "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "BFS validation failed: $log" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$graph" "$version" "$(grep '^- Repeat' "$log")"
    done
    if [[ $profile == yes ]]; then
        for version in "${profiles[@]}"; do
            log="$out/$graph.${version}_profile.log"
            cat "$out/$graph.gpu.csv" > "$log"
            printf 'Slurm job: %s\n' "${SLURM_JOB_ID:?}" >> "$log"
            DFQ_SOURCE="$source" DFQ_SHUFFLE=1 DFQ_REPEAT=5 "$out/${version}_profile" "$input" >> "$log" 2>&1
            if [[ $(grep -c '^- Error = 0$' "$log") != 5 ]] ||
               ! grep -q '^- Repeat = 5, Avg Time = .*ms, Failed = 0$' "$log"; then
                echo "Profile BFS validation failed: $log" >&2
                exit 1
            fi
            printf '%s %s_profile: %s\n' "$graph" "$version" "$(grep '^- Repeat' "$log")"
        done
    fi
    exit
fi

if (( $# != 2 )) || [[ $1 != datasets && $1 != sources ]] ||
   [[ ! $2 =~ ^[0-9]+$ ]] || (( ${#2} > 6 )); then
    echo "Usage: bash tools/benchmark_adaptive_edge.sh datasets|sources ORDER_OFFSET" >&2
    exit 2
fi
mode=$1
offset=$((10#$2))
out="$PWD/results/adaptive-edge-$mode-$(date +%Y%m%d-%H%M%S)"
mkdir "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
if [[ $mode == datasets ]]; then
    datasets=(amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
else
    datasets=(graph500-scale18-ef16 soc-catster)
fi
inputs=()
for dataset in "${datasets[@]}"; do inputs+=("datasets/csr/$dataset.txt"); done
printf '%s\n' "$offset" > "$out/order-offset.txt"
"$nvcc" --version > "$out/nvcc.txt"
cat /proc/driver/nvidia/version > "$out/kernel-driver.txt"
readlink -f /usr/lib/x86_64-linux-gnu/libcuda.so.1 > "$out/cuda-driver-library.txt"
if [[ $mode == sources ]]; then
    python3 tools/select_edge_sources.py "${inputs[@]}" > "$out/sources.csv"
else
    printf 'dataset,kind,source,degree\n' > "$out/sources.csv"
    for ((i=0; i<${#datasets[@]}; ++i)); do
        read -r vertices edges source < "${inputs[$i]}"
        printf '%s,default,%s,\n' "${datasets[$i]}" "$source" >> "$out/sources.csv"
    done
fi
sha256sum dfq_s_2048/bfs.cu tools/shuffle_graph.cuh tools/dfq_balanced_scan.cuh \
    tools/benchmark_adaptive_edge.sh tools/select_edge_sources.py tools/summarize_adaptive_edge.py \
    tools/benchmark_cuda_identity.cu "$out/sources.csv" "${inputs[@]}" > "$out/sha256.txt"
common=(-O3 -std=c++17 -arch=sm_120 -DDFQ_BENCH_SOURCE)
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/benchmark_cuda_identity.cu -o "$out/benchmark_cuda_identity"
for version in "${versions[@]}"; do
    flags=()
    case "$version" in
        adaptive) flags=(-DDFQ_ADAPTIVE_SCAN) ;;
        split_rotate) flags=(-DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE) ;;
        adaptive_split_rotate) flags=(-DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE) ;;
        adaptive_edge_fast) flags=(-DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH) ;;
        adaptive_edge_level) flags=(-DDFQ_ADAPTIVE_SCAN -DDFQ_EDGE_SPLIT -DDFQ_EDGE_ROTATE -DDFQ_EDGE_FASTPATH -DDFQ_EDGE_LEVEL_ADAPTIVE) ;;
    esac
    "$nvcc" "${common[@]}" "${flags[@]}" dfq_s_2048/bfs.cu -o "$out/$version"
    if [[ $mode == sources && $version != adaptive_edge_fast ]]; then
        "$nvcc" "${common[@]}" "${flags[@]}" -DDFQ_EDGE_PROFILE dfq_s_2048/bfs.cu -o "$out/${version}_profile"
    fi
done
printf 'Results: %s\n' "$out"
i=0
while IFS=, read -r dataset kind source degree; do
    [[ $dataset == dataset ]] && continue
    graph="$dataset.$kind"
    profile=no
    [[ $mode == sources ]] && profile=yes
    if ! srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        bash tools/benchmark_adaptive_edge.sh --run "$out" "$graph" "datasets/csr/$dataset.txt" \
        "$source" "$((i + offset))" "$profile" < /dev/null > "$out/$graph.slurm.log" 2>&1; then
        cat "$out/$graph.slurm.log" >&2
        echo "Dataset/source failed: $graph; partial results retained in $out" >&2
        exit 1
    fi
    cat "$out/$graph.slurm.log"
    i=$((i + 1))
done < "$out/sources.csv"
python3 tools/summarize_adaptive_edge.py "$out" "$mode" | tee "$out/summary.md"
