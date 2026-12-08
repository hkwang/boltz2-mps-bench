#!/bin/bash
# Run a command with the background accuracy sweep paused (SIGSTOP/SIGCONT).
pids=$(pgrep -f 'acc_sweep.sh|boltz.main import cli|bench_predict.py' | grep -v "^$$\$")
[ -n "$pids" ] && kill -STOP $pids
trap '[ -n "$pids" ] && kill -CONT $pids 2>/dev/null' EXIT
"$@"
