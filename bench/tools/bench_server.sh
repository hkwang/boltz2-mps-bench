#!/bin/bash
# usage: bench_server.sh <tag> [env assignments...]
# Starts `boltz serve` with the given environment, warms it with one request per target, then times
# 3 requests per target through the `boltz` client (wall clock of the client process).
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"; cd $ROOT
tag=$1; shift
SOCK=/tmp/boltz-bench-$$.sock
out=$ROOT/bench/results/$tag; mkdir -p $out
env "$@" ./env/bin/boltz serve --socket $SOCK > $out/server.log 2>&1 &
SP=$!
for i in $(seq 1 120); do [ -S $SOCK ] && break; sleep 0.5; done
run() { local t=$1 r=$2; shift 2; local d=$out/${t}_r$r; rm -rf $d
  local s=$(python3 -c 'import time;print(time.time())')
  local inp=bench/inputs/$t.yaml; [ -f $inp ] || inp=bench/inputs_pdb/$t.yaml
  env "$@" BOLTZ_SERVER=$SOCK ./env/bin/boltz predict $inp --accelerator mps --out_dir $d --seed 0 --override > $d.log 2>&1
  local rc=$? e=$(python3 -c 'import time;print(time.time())')
  echo "$tag $t r$r exit=$rc wall=$(python3 -c "print(round($e-$s,2))") $(bench/tools/power_state.sh)"; }
TGTS=${TARGETS:-l0092_gal pdl1_hbr35dm}
for t in $TGTS; do run $t warm "$@"; done
for r in 0 1 2; do for t in $TGTS; do run $t $r "$@"; done; done
kill $SP; wait $SP 2>/dev/null
