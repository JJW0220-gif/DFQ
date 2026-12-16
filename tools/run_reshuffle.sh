#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

out="$PWD/results/reshuffle-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$out"
nvcc=${NVCC:-/usr/local/cuda/bin/nvcc}
"$nvcc" --version > "$out/nvcc.txt"
sha256sum datasets/csr/*.txt > "$out/input-sha256.txt"
for v in base dfq_g_2048 dfq_s_2048; do
    "$nvcc" -O3 -std=c++17 -arch=sm_120 "$v/bfs.cu" -o "$out/$v"
done
"$nvcc" -O3 -std=c++17 -arch=sm_120 tools/test_shuffle_graph.cu -o "$out/test_shuffle"
printf 'Results: %s\n' "$out"

srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
    bash -c 'nvidia-smi --query-gpu=name,driver_version --format=csv && "$1"' \
    _ "$out/test_shuffle" > "$out/test.log" 2>&1

versions=(base dfq_g_2048 dfq_s_2048)
datasets=(amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google)
for d in "${datasets[@]}"; do
    for v in "${versions[@]}"; do
        log="$out/$v.$d.log"
        attempt=0
        while ! DFQ_SHUFFLE=1 DFQ_REPEAT=100 srun -p nvidia --gres=gpu:nvidia:1 \
            --cpus-per-task=2 -t 00:05:00 "$out/$v" "datasets/csr/$d.txt" > "$log" 2>&1; do
            attempt=$((attempt + 1))
            if (( attempt >= 20 )) || ! grep -q QOSMaxSubmitJobPerUserLimit "$log"; then
                echo "Failed: $v $d (see $log)" >&2
                exit 1
            fi
            sleep 5
        done
        if [[ $(grep -c '^- Error = 0$' "$log") != 100 ]] ||
           ! grep -q '^- Repeat = 100, Avg Time = .*ms, Failed = 0$' "$log"; then
            echo "Validation failed: $v $d (see $log)" >&2
            exit 1
        fi
        printf '%s %s: %s\n' "$v" "$d" "$(grep '^- Repeat' "$log")"
    done
done
python3 tools/summarize_reshuffle.py "$out"
