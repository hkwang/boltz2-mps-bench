#!/bin/bash
# usage: cold3.sh <tag> [ENV=V ...] ; 3 cold runs per benchmark target, prints wall/predict_step
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd $ROOT
tag=$1; shift
for r in 0 1 2; do for t in ${TARGETS:-l0092_gal pdl1_hbr35dm}; do
  env "$@" bench/tools/run_bench.sh $tag $t $r
  ./env/bin/python - $ROOT/bench/results/$tag/${t}_r$r/metrics.json <<'PY'
import json,sys; m=json.load(open(sys.argv[1])); 
print(sys.argv[1].split('/')[-3], sys.argv[1].split('/')[-2], {k: (round(v,2) if isinstance(v,float) else v) for k,v in m.items() if k in ('wall_s','predict_step_s','ckpt_load_s','peak_mps_driver_gb','peak_rss_gb')})
PY
  echo "  $(bench/tools/power_state.sh)"
done; done
