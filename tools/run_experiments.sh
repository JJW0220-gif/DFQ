#!/bin/bash
# Submits one Slurm job per (version, dataset); each job runs BFS 100 times in-process.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results/logs
versions="base dfq_g_2048 dfq_s_2048"
datasets="amazon0302 appu com-lj com-orkut graph500-scale18-ef16 soc-catster web-BerkStan web-Google"
for v in $versions; do
  for d in $datasets; do
    log=results/logs/$v.$d.log
    [ -s "$log" ] && grep -q "Repeat = 100" "$log" && continue
    until DFQ_REPEAT=100 srun -p nvidia --gres=gpu:nvidia:1 --cpus-per-task=2 -t 00:05:00 \
        "./$v/bfs" "datasets/csr/$d.txt" > "$log" 2>&1 && grep -q "Repeat = 100" "$log"; do
      grep -q QOSMaxSubmit "$log" || { echo "FAILED $v $d"; break; }
      sleep 5
    done
    echo "done $v $d: $(grep Repeat "$log")"
  done
done
echo ALL_FINISHED
