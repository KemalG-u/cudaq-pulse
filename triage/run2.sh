#!/usr/bin/env bash
# Second round: repros adjusted after the first run (see run_all.sh).
set -u
PY=${1:-python}
R=$(pwd)
export PYTHONPATH="$R/build/dev/python:$R"
export OMP_NUM_THREADS=1 PYTHONWARNINGS=ignore
run() { local name=$1 t=$2 dir=$3; shift 3
  echo; echo "=================== $name"
  ( cd "$dir" && timeout "$t" "$@" ) 2>&1 | tail -n 80
  echo "[exit ${PIPESTATUS[0]}]"; }
T=$R/triage
run "kernel-calls N5 plain: plain3 kernel vs load" 300 $R $PY $T/kcalls/c26b_plain.py
run "kernel-calls READ4 plain: iteration labels" 300 $R $PY $T/kcalls/r4_plain.py
run "definition copy on a timestep drops an offset" 300 $T/misc $PY defcopy_offset.py
run "sync on a delayed line, set_frequency" 300 $T/misc $PY sync_delay2.py
run "CALDB F4 (p2b 1 4 0 0 0 2 cx alap)" 300 $T/caldb $PY p2b.py 1 4 0 0 0 2 cx alap
( cd $T/tonefuzz && timeout 1800 $PY tf.py late 0 40 > /tmp/tf_late2.jsonl 2>/dev/null )
echo; echo "=================== tone fuzz late 0-39 per seed"; cat /tmp/tf_late2.jsonl
run "tone fuzz oracle sanity and two past programs" 900 $T/tonefuzz $PY sanity.py /tmp/tf_late2.jsonl
