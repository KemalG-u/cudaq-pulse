#!/usr/bin/env bash
# Runs every REVISIT repro against this build; each prints its own result.
# Usage (from the repository root): triage/run_all.sh <python>
set -u
PY=${1:-python}
R=$(pwd)
export PYTHONPATH="$R/build/dev/python:$R"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONWARNINGS=ignore
run() { # name timeout cwd cmd...
  local name=$1 t=$2 dir=$3; shift 3
  echo; echo "=================== $name"
  ( cd "$dir" && timeout "$t" "$@" ) 2>&1 | tail -n 60
  echo "[exit ${PIPESTATUS[0]}]"
}
T=$R/triage
run "skipwalk sanity (walk switch on: walk of 1e8 trips times out)" 200 $T/skipwalk env SW_TIMEOUT=60 $PY sw.py 'file:cases/big.mlir:asap:{}'
run "#762 skip/walk: S53 S362 S923 (all their cases)" 1500 $T/skipwalk $PY sw.py S:53 S:362 S:923
run "stated outer, unstated inner: U3064 U3510 T464" 900 $T/skipwalk $PY sw.py \
  'file:cases/U3064.mlir:rcp:{"max_drives": 3, "max_readouts": 1}' \
  'file:cases/U3510.mlir:alap_rcp:{"max_drives": 2, "max_readouts": 1}' \
  'file:cases/T464.mlir:alap_rcp:{"max_drives": 3, "max_readouts": 2}'
run "skip refuses where walk accepts and others: S581 S466 S738 S615 S750 S686 S1312" 2400 $T/skipwalk $PY sw.py S:581 S:466 S:738 S:615 S:750 S:686 S:1312
run "nested stated loops" 600 $T/misc $PY nested_stated.py
run "alap_rcp lane choice" 300 $T/misc $PY lane_choice.py
run "sync on a delayed line, tone change" 300 $T/misc $PY sync_delay.py
run "schedule_block verifier, coupling line" 120 $T/misc $PY block_verifier.py
run "slew check of a kept loop with set_phase" 900 $T/misc $PY slew_rounds.py
run "flux CZ messages" 900 $T/misc $PY flux_msgs.py "$R"
run "definition copy on a timestep drops an offset" 300 $T/misc $PY defcopy_offset.py
run "rolled outer loop: inner window unfilled" 600 $R $PY $T/misc/nested_rolled_fill.py
run "program.schedule vs twin (WCL F2)" 1200 $T/misc $PY wcl_f2.py "$R"
run "tree agreement of a coupling-line program (cat8)" 300 $R $PY $T/misc/cat8_tree.py
run "pumped coupling default step (cat)" 900 $T/misc $PY p6_step.py
run "kernel-calls N5: c26b" 600 $R $PY $T/kcalls/c26b.py
run "kernel-calls N5 wider: r3_lost_plain" 300 $R $PY $T/kcalls/r3_lost_plain.py
run "kernel-calls READ4: r4_iter" 300 $R $PY $T/kcalls/r4_iter.py
run "phase residuals: small kernels" 300 $R $PY $T/phase/phase_ulp.py
run "phase residuals: small kernels 2" 300 $R $PY $T/phase/phase_ulp2.py
run "phase residuals: memory gadgets example" 1200 $R $PY $T/phase/phase_check.py $T/phase/example_dump.py $T/phase/transmon_surface17_memory_gadgets.py
run "NA move: pickle twice (dump)" 300 $T/na $PY _tc/r2/p_b1.py dump /tmp/triage_na.pkl
run "NA move: pickle twice (load)" 300 $T/na $PY _tc/r2/p_b1.py load /tmp/triage_na.pkl
run "NA move: to= refusal names" 300 $T/na $PY _tc/r1/p_refuse.py
run "CALDB F4: sync after a readout call under alap (p2b 1 4 0 0 0 1 cx alap)" 300 $T/caldb $PY p2b.py 1 4 0 0 0 1 cx alap
echo; echo "=================== tone-change fuzz (late, lated, lateh)"
for m in late lated lateh; do
  ( cd $T/tonefuzz && timeout 2400 $PY tf.py $m 0 ${TF_SEEDS:-100} > /tmp/tf_$m.jsonl 2>/tmp/tf_$m.err ) &
done
wait
$PY - <<'PYEOF'
import json
for m in ("late", "lated", "lateh"):
    recs = [json.loads(l) for l in open(f"/tmp/tf_{m}.jsonl") if l.startswith("{")]
    progs = past = early = errs = 0
    ex = []
    for r in recs:
        progs += 1
        if "fatal" in r:
            errs += 1; ex.append((r["seed"], r["fatal"][:120])); continue
        vals = [v for k, v in r.items() if k in ("asap", "alap", "rcp", "alap_rcp")]
        if any(isinstance(v, list) and v[0] > 0 for v in vals): past += 1
        if any(isinstance(v, list) and v[1] > 0 for v in vals): early += 1
        errs += sum(1 for v in vals if isinstance(v, str) and v.startswith("ERR"))
        ex += [(r["seed"], v[:140]) for v in vals if isinstance(v, str) and v.startswith("ERR")][:1]
    print(f"{m}: {progs} programs; past the pulse (any policy) {past}; early {early}; errors {errs}; e.g. {ex[:3]}")
PYEOF
tail -3 /tmp/tf_late.err
