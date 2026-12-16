#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ ${1:-} == --run ]]; then
    out=$2
    nvidia-smi --query-gpu=name,driver_version --format=csv > "$out/gpu.txt"
    for round in 1 2 3; do
        # Rotate the order to reduce systematic warmup and clock effects.
        versions=(base dfq_g_2048 dfq_s_2048 steal8 steal32 steal128 steal512 chunk8 chunk16 chunk32 chunk64)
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
    for n in 8 32 128 512; do
        for dataset in amazon0302 graph500-scale18-ef16; do
            log="$out/steal$n.$dataset.log"
            DFQ_SHUFFLE=1 DFQ_REPEAT=3 "$out/steal$n" "datasets/csr/$dataset.txt" > "$log" 2>&1
            if [[ $(grep -c '^- Error = 0$' "$log") != 3 ]] ||
               ! grep -q '^- Repeat = 3, Avg Time = .*ms, Failed = 0$' "$log"; then
                echo "Validation failed: $log" >&2
                exit 1
            fi
        done
        for n in 8 16 32 64; do
            for dataset in amazon0302 graph500-scale18-ef16; do
                log="$out/chunk$n.$dataset.log"
                DFQ_SHUFFLE=1 DFQ_REPEAT=3 "$out/chunk$n" "datasets/csr/$dataset.txt" > "$log" 2>&1
                if [[ $(grep -c '^- Error = 0$' "$log") != 3 ]] ||
                   ! grep -q '^- Repeat = 3, Avg Time = .*ms, Failed = 0$' "$log"; then
                    echo "Validation failed: $log" >&2
                    exit 1
                fi
            done
        done
        DFQ_SHUFFLE=1 DFQ_REPEAT=100 "$out/steal32-stats" datasets/csr/appu.txt > "$out/steal32-stats.log" 2>&1
    done
    python3 tools/summarize_steal.py "$out"
    exit
fi

out="$PWD/results/steal-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
"$nvcc" --version > "$out/nvcc.txt"
for v in base dfq_g_2048 dfq_s_2048; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 "$v/bfs.cu" -o "$out/$v"
done
for n in 8 32 128 512; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_STEAL_BATCH="$n" \
        dfq_g_2048/bfs.cu -o "$out/steal$n"
done
for n in 8 16 32 64; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_STEAL_BATCH="$n" \
        -DDFQ_CHUNK_SCHEDULER dfq_g_2048/bfs.cu -o "$out/chunk$n"
done
"$nvcc" -O3 -std=c++17 -arch=sm_120 -DDFQ_STEAL_BATCH=32 \
    -DDFQ_STEAL_STATS dfq_g_2048/bfs.cu -o "$out/steal32-stats"
printf 'Results: %s\n' "$out"
srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
    bash tools/benchmark_steal.sh --run "$out"
