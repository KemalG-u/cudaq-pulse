import sys
from _tc_read.fuzz1 import lower, v1rows
from _tc_read.gen import program
from _tc_read.truth import Path
seed = int(sys.argv[1]); lo, hi = int(sys.argv[2]), int(sys.argv[3])
src, clock = program(seed)
_, low = lower(src, clock, 0, None)
rows = v1rows(low)
ev = low.export_to_controller(version=1)["events"]
for e in ev:
    if lo <= e["start_cycles"] <= hi and e["kind"] in ("drive", "readout"):
        print("EXP", e["start_cycles"], e["line"], e["kind"], e["iteration"], e.get("conditions") and [(c["branch"], c["arm"]) for c in e["conditions"]])
p = Path(low.mlir(), ev and low.export_to_controller(version=1)["lines"], lambda: True)
got = p.run()
for k in sorted(got):
    if lo <= k[0] <= hi:
        print("TRU", k, k in rows)
