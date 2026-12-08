#!/bin/bash
# Keep the battery above 5%: pause GPU jobs at <= 8% while discharging, resume at >= 15%.
PAT='acc_sweep.sh|boltz.main import cli|bench_predict.py|boltz serve|bench/tools/.*\.py|run_bench.sh|cli_cachestats.py'
paused=0
while true; do
  b=$(pmset -g batt | grep -o '[0-9]*%' | tr -d '%')
  if [ "$paused" = 0 ] && [ "${b:-100}" -le 8 ]; then
    pids=$(pgrep -f "$PAT" | grep -v "^$$\$"); [ -n "$pids" ] && kill -STOP $pids
    paused=1; echo "$(date '+%F %T') battery $b%: paused $pids"
  elif [ "$paused" = 1 ] && [ "${b:-0}" -ge 15 ]; then
    pids=$(pgrep -f "$PAT" | grep -v "^$$\$"); [ -n "$pids" ] && kill -CONT $pids
    paused=0; echo "$(date '+%F %T') battery $b%: resumed"
  fi
  sleep 20
done
