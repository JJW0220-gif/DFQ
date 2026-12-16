#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run ]]; then
    out=$2
    nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > "$out/gpu.txt"
    "$out/test_dfq_warp_scan" > "$out/index-test.log" 2>&1
    versions=(base dfq_g_2048 dfq_s_2048 warp_g warp_s balanced_g balanced_s)
    for round in 1 2 3 4 5; do
        for ((i=0; i<${#versions[@]}; i++)); do
            v=${versions[$(((i + round - 1) % ${#versions[@]}))]}
            log="$out/$v.$round.log"
            DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$v" datasets/csr/appu.txt > "$log" 2>&1
            if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
               ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
                echo "Validation failed: $log" >&2
                exit 1
            fi
            printf '%s round %s: %s\n' "$v" "$round" "$(grep '^- Repeat' "$log")"
        done
    done
    for dataset in amazon0302 graph500-scale18-ef16 com-orkut; do
        for v in warp_g warp_s balanced_g balanced_s; do
            log="$out/$v.$dataset.log"
            DFQ_SHUFFLE=1 DFQ_REPEAT=3 "$out/$v" "datasets/csr/$dataset.txt" > "$log" 2>&1
            if [[ $(grep -c '^- Error = 0$' "$log") != 3 ]] ||
               ! grep -q '^- Repeat = 3, Avg Time = .*ms, Failed = 0$' "$log"; then
                echo "Validation failed: $log" >&2
                exit 1
            fi
        done
    done
    for v in dfq_g_stats warp_g_stats balanced_g_stats; do
        log="$out/$v.log"
        DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/$v" datasets/csr/appu.txt > "$log" 2>&1
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $log" >&2
            exit 1
        fi
    done
    python3 tools/summarize_warp_scan.py "$out"
    exit
fi

out="$PWD/results/warp-scan-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
"$nvcc" --version > "$out/nvcc.txt"
sha256sum base/bfs.cu dfq_g_2048/bfs.cu dfq_s_2048/bfs.cu \
    tools/dfq_warp_scan.cuh tools/dfq_balanced_scan.cuh tools/shuffle_graph.cuh \
    datasets/csr/{appu,amazon0302,graph500-scale18-ef16,com-orkut}.txt > "$out/sha256.txt"
for v in base dfq_g_2048 dfq_s_2048; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 "$v/bfs.cu" -o "$out/$v"
done
for v in g s; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_WARP_STRIPED_SCAN \
        "dfq_${v}_2048/bfs.cu" -o "$out/warp_$v"
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_BALANCED_SCAN \
        "dfq_${v}_2048/bfs.cu" -o "$out/balanced_$v"
done
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_FRONTIER_STATS \
    dfq_g_2048/bfs.cu -o "$out/dfq_g_stats"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_FRONTIER_STATS -DDFQ_WARP_STRIPED_SCAN \
    dfq_g_2048/bfs.cu -o "$out/warp_g_stats"
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_FRONTIER_STATS -DDFQ_BALANCED_SCAN \
    dfq_g_2048/bfs.cu -o "$out/balanced_g_stats"
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/test_dfq_warp_scan.cu -o "$out/test_dfq_warp_scan"
printf 'Results: %s\n' "$out"
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
    bash tools/benchmark_warp_scan.sh --run "$out"
