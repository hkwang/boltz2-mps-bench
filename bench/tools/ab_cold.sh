#!/bin/bash
# usage: ab_cold.sh <tagA> <srcA> <tagB> <srcB> [ENV=V ...]
# Cold `boltz predict` runs alternating A, B per target, 3 rounds, same env apart from PYTHONPATH. Prints wall seconds.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd $ROOT
ta=$1 sa=$2 tb=$3 sb=$4; shift 4
for r in 0 1 2; do for t in ${TARGETS:-l0092_gal pdl1_hbr35dm}; do for pair in "$ta:$sa" "$tb:$sb"; do
  tag=${pair%%:*} src=${pair#*:}
  out=bench/results/cli/$tag/${t}_r$r; rm -rf $out; mkdir -p $out
  /usr/bin/time -p env PYTHONPATH=$src "$@" ./env/bin/boltz predict bench/inputs/$t.yaml --accelerator mps --out_dir $out/pred --seed 0 --override > $out/log.txt 2> $out/time.txt
  echo "$tag $t r$r $(grep real $out/time.txt | awk '{print $2}') s  $(bench/tools/power_state.sh)"
done; done; done
