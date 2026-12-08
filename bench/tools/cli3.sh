#!/bin/bash
# usage: cli3.sh <tag> [ENV=V ...] ; 3 cold runs per target of the real `boltz predict` console command
# (stock: tag starting with "stock" runs snap_stock via python -c, its entry point). Prints wall seconds.
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd $ROOT
tag=$1; shift
for r in 0 1 2; do for t in ${TARGETS:-l0092_gal pdl1_hbr35dm}; do
  out=bench/results/cli/$tag/${t}_r$r; rm -rf $out; mkdir -p $out
  if [[ $tag == stock* ]]; then cmd=(./env/bin/python -c "from boltz.main import cli; cli()"); envs=(PYTHONPATH=$ROOT/snap_stock/src)
  else cmd=(./env/bin/boltz); envs=(); fi
  /usr/bin/time -p env "${envs[@]}" "$@" "${cmd[@]}" predict bench/inputs/$t.yaml --accelerator mps --out_dir $out/pred --seed 0 --override > $out/log.txt 2> $out/time.txt
  echo "$tag $t r$r $(grep real $out/time.txt | awk '{print $2}') s  $(bench/tools/power_state.sh)"
done; done
