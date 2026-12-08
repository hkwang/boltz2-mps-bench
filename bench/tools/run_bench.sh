#!/bin/bash
# usage: run_bench.sh <tag> <target> <rep> [extra boltz args...]
# Runs one clean (no phase hooks) boltz predict via the harness under /usr/bin/time -l.
set -u
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
tag=$1; tgt=$2; rep=$3; shift 3
out=$ROOT/bench/results/${tag}/${tgt}_r${rep}
mkdir -p "$out"
cd "$ROOT"
/usr/bin/time -l ./env/bin/python bench/tools/bench_predict.py "$out/metrics.json" -- \
  bench/inputs/${tgt}.yaml --accelerator mps --out_dir "$out/pred" --seed 0 --override "$@" \
  > "$out/log.txt" 2> "$out/stderr.txt"
echo "exit=$?" >> "$out/log.txt"
grep -E 'real|peak memory footprint|maximum resident' "$out/stderr.txt" | tail -4 > "$out/time_l.txt"
